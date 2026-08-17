import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from common import (
    add_model_args,
    build_model,
    get_sti_profile,
    is_lite_model,
    is_two_stage_model,
    load_baseline_into_ecsi,
    load_baseline_into_coarse,
    load_baseline_into_local_refiner,
    load_srssn_into_srssn_ecsi,
    load_sti_into_ec_sti,
    load_b4_into_ecsi,
    load_checkpoint,
    make_optimizer,
    make_ec_sti_optimizer,
    make_ecsi_optimizer,
    make_srssn_ecsi_optimizer,
    make_srssn_tailft_optimizer,
    model_config_from_args,
    resolve_device,
    save_checkpoint,
    set_coarse_trainable,
    sti_display_name,
)
from srssn import (
    ec_sti_gain_prediction_loss,
    evaluate_batch,
    pit_si_snr_gain_loss,
    pit_si_snr_loss,
    residual_refinement_loss,
    teacher_gap_distillation_loss,
    teacher_gap_exchange_loss,
)
from srssn.data import LibriMixDataset
from srssn.easr import make_easr_gate_labels
from srssn.ecsi_mechanism import (
    S34_STAT_KEYS,
    ecsi_anchor_losses,
    ecsi_mechanism_losses,
    zero_s34_stats,
)
from srssn.metrics import markdown_table
from srssn.trajectory import (
    TrajectoryHook,
    find_block_container,
    trajectory_distillation_loss,
)


METRIC_KEYS = ["SI-SNRi", "SI-SDRi", "SNRi", "SDRi", "SSNRi"]


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline or SRSSN on LibriMix")
    add_model_args(parser)
    parser.add_argument("--librimix-root", required=True)
    parser.add_argument("--mode", choices=["min", "max"], default="min")
    parser.add_argument("--train-subset", default="train-100")
    parser.add_argument("--valid-subset", default="dev")
    parser.add_argument("--mix-type", default="mix_clean")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--accum-steps",
        type=int,
        default=1,
        help="Accumulate gradients over N mini-batches before optimizer.step().",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use CUDA mixed precision training.",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=1.0,
        help="Global gradient norm limit; 0 disables clipping.",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--coarse-lr",
        type=float,
        default=None,
        help="Learning rate for coarse encoder/separator/decoder. Defaults to --lr.",
    )
    parser.add_argument("--segment-seconds", type=float, default=2.0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--valid-batches", type=int, default=50)
    parser.add_argument("--coarse-loss-weight", type=float, default=1.0)
    parser.add_argument("--base-loss-weight", type=float, default=0.0)
    parser.add_argument("--refine-loss-weight", type=float, default=1.0)
    parser.add_argument("--residual-l1-weight", type=float, default=1e-4)
    parser.add_argument(
        "--freeze-base",
        action="store_true",
        help="Freeze the complete B4 base of local_sparse_refiner.",
    )
    parser.add_argument(
        "--unfreeze-base-epoch",
        type=int,
        default=0,
        help="First epoch that unfreezes the S31 B4 base; 0 keeps it frozen.",
    )
    parser.add_argument(
        "--base-learning-rate",
        type=float,
        default=None,
        help="S31 B4 base learning rate; defaults to --coarse-lr then --lr.",
    )
    parser.add_argument("--gain-margin", type=float, default=0.3)
    parser.add_argument("--gain-loss-weight", type=float, default=0.0)
    parser.add_argument("--residual-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--teacher-checkpoint",
        default="",
        help="Optional frozen teacher checkpoint used only when teacher gap loss is enabled.",
    )
    parser.add_argument(
        "--teacher-gap-loss-weight",
        type=float,
        default=0.0,
        help="Weight for Teacher-Gap Guided Exchange Contrast loss. 0 disables it.",
    )
    parser.add_argument(
        "--teacher-gap-mode",
        choices=["global", "local"],
        default="local",
        help="Use all frames or only high teacher-gap frames for TGEC.",
    )
    parser.add_argument("--teacher-gap-quantile", type=float, default=0.70)
    parser.add_argument("--teacher-gap-min", type=float, default=0.0)
    parser.add_argument("--teacher-gap-n-fft", type=int, default=256)
    parser.add_argument("--teacher-gap-hop-length", type=int, default=64)
    parser.add_argument("--teacher-gap-win-length", type=int, default=256)
    parser.add_argument(
        "--distill-mode",
        choices=["none", "global", "local"],
        default="none",
        help="S25 full-separator distillation mode. none disables teacher loading.",
    )
    parser.add_argument(
        "--anchor-checkpoint",
        default="",
        help="Frozen anchor checkpoint required for local full-separator distillation.",
    )
    parser.add_argument("--distill-loss-weight", type=float, default=0.0)
    parser.add_argument("--distill-quantile", type=float, default=0.70)
    parser.add_argument("--distill-min-gap", type=float, default=0.0)
    parser.add_argument("--distill-n-fft", type=int, default=256)
    parser.add_argument("--distill-hop-length", type=int, default=64)
    parser.add_argument("--distill-win-length", type=int, default=256)
    parser.add_argument("--traj-teacher-checkpoint", default="")
    parser.add_argument("--traj-distill-weight", type=float, default=0.0)
    parser.add_argument("--traj-map", default="3:3,4:6")
    parser.add_argument("--traj-layer-weights", default="3:0.5,4:1.0")
    parser.add_argument("--baseline-freeze-prefix-blocks", type=int, default=0)
    parser.add_argument(
        "--init-baseline-checkpoint",
        default="",
        help="Load a trained V0 baseline into the coarse stage of two-stage models.",
    )
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Strictly initialize the whole model from a checkpoint of the same model kind.",
    )
    parser.add_argument("--resume-checkpoint", default="")
    parser.add_argument(
        "--resume-mode",
        choices=["full", "weights_only"],
        default="full",
    )
    parser.add_argument(
        "--init-sti-checkpoint",
        default="",
        help="Strict-except-gate STI-2 initialization for --model ec_sti.",
    )
    parser.add_argument("--ec-sti-gate-lr", type=float, default=1e-3)
    parser.add_argument("--ec-sti-gate-only-epochs", type=int, default=3)
    parser.add_argument("--ec-sti-gain-loss-weight", type=float, default=0.1)
    parser.add_argument("--ec-sti-gain-loss-beta", type=float, default=0.1)
    parser.add_argument("--ecsi-init-from-b4", default="")
    parser.add_argument("--ecsi-init-from-baseline", default="")
    parser.add_argument("--validate-before-training", action="store_true")
    parser.add_argument("--ecsi-aux-loss-weight", type=float, default=0.0)
    parser.add_argument("--ecsi-trunk-lr", type=float, default=5e-4)
    parser.add_argument("--ecsi-lr", type=float, default=1e-3)
    parser.add_argument("--ecsi-error-loss-weight", type=float, default=0.0)
    parser.add_argument("--ecsi-anchor-checkpoint", default=None)
    parser.add_argument("--ecsi-easy-anchor-loss-weight", type=float, default=0.0)
    parser.add_argument("--ecsi-global-anchor-loss-weight", type=float, default=0.0)
    parser.add_argument("--ecsi-anchor-interval", type=int, default=1)
    parser.add_argument(
        "--ecsi-anchor-detach-teacher",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--freeze-coarse-epochs",
        type=int,
        default=0,
        help="Freeze the coarse stage for the first N epochs when using twostage/srssn.",
    )
    parser.add_argument(
        "--coarse-unfreeze-scope",
        choices=["all", "decoder"],
        default="all",
        help="Which coarse-stage modules to unfreeze after freeze-coarse-epochs.",
    )
    parser.add_argument(
        "--multiexit-early-select-weight",
        type=float,
        default=0.0,
        help="Checkpoint selection weight for multiexit early SI-SNRi.",
    )
    parser.add_argument(
        "--multiexit-train-mode",
        choices=["joint", "early_adapter", "branch_early"],
        default="joint",
        help="joint: train normal multiexit; early_adapter: freeze B6 and train only early adapter/head.",
    )
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()
    if args.model == "ecsi" and args.ecsi_update_mode == "residual_calibrated":
        provided = {
            token.split("=", 1)[0]
            for token in sys.argv[1:]
            if token.startswith("--")
        }
        s33b_defaults = {
            "--batch-size": ("batch_size", 2),
            "--accum-steps": ("accum_steps", 2),
            "--grad-clip-norm": ("grad_clip_norm", 0.5),
            "--ecsi-trunk-lr": ("ecsi_trunk_lr", 0.0),
            "--ecsi-lr": ("ecsi_lr", 1e-4),
            "--ecsi-consistency-lambda": ("ecsi_consistency_lambda", 0.0),
            "--ecsi-final-consistency-lambda": (
                "ecsi_final_consistency_lambda",
                0.0,
            ),
            "--ecsi-update-scale-min": ("ecsi_update_scale_min", 0.001),
            "--ecsi-update-scale-max": ("ecsi_update_scale_max", 0.08),
            "--ecsi-update-scale-init": ("ecsi_update_scale_init", 0.02),
        }
        for option, (attribute, value) in s33b_defaults.items():
            if option not in provided:
                setattr(args, attribute, value)
        if "--ecsi-freeze-trunk-epochs" not in provided:
            args.ecsi_freeze_trunk_epochs = args.epochs
    return args


def dataloader_kwargs(args, shuffle):
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")
    if args.prefetch_factor < 1:
        raise ValueError("--prefetch-factor must be >= 1")
    kwargs = {
        "batch_size": args.batch_size,
        "shuffle": shuffle,
        "num_workers": args.num_workers,
        "worker_init_fn": seed_worker,
        "generator": torch.Generator().manual_seed(
            args.seed + (0 if shuffle else 10000)
        ),
        "pin_memory": bool(args.pin_memory),
    }
    if args.num_workers > 0:
        kwargs["prefetch_factor"] = args.prefetch_factor
        kwargs["persistent_workers"] = bool(args.persistent_workers)
    return kwargs


def make_loader(args, subset, shuffle):
    dataset = LibriMixDataset(
        args.librimix_root,
        sample_rate=args.sample_rate,
        mode=args.mode,
        subset=subset,
        mix_type=args.mix_type,
        num_speakers=args.num_speakers,
        segment_seconds=args.segment_seconds,
        random_crop=shuffle,
    )
    return DataLoader(dataset, **dataloader_kwargs(args, shuffle))


def teacher_gap_enabled(args):
    return args.teacher_gap_loss_weight > 0.0


def validate_teacher_gap_args(args):
    if not teacher_gap_enabled(args):
        return
    if not args.teacher_checkpoint:
        raise ValueError("--teacher-checkpoint is required when teacher gap loss is enabled")
    if args.model != "srssn_lite":
        raise ValueError("teacher gap loss is only supported for --model srssn_lite")
    if args.lite_refine_domain != "latent":
        raise ValueError("teacher gap loss requires --lite-refine-domain latent")
    if args.latent_refiner_rule != "exchange":
        raise ValueError("teacher gap loss requires --latent-refiner-rule exchange")


def load_teacher_model(args, device):
    if not teacher_gap_enabled(args):
        return None
    teacher_model, _, teacher_kind = load_checkpoint(
        args.teacher_checkpoint,
        map_location=device,
    )
    teacher_model.to(device)
    teacher_model.eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad_(False)
    print(f"loaded frozen teacher checkpoint ({teacher_kind}) from {args.teacher_checkpoint}")
    return teacher_model


def distill_enabled(args):
    return args.distill_mode != "none" and args.distill_loss_weight > 0.0


def validate_distill_args(args):
    if not distill_enabled(args):
        return
    if args.model != "baseline":
        raise ValueError("S25 distillation is only supported for --model baseline")
    if not args.teacher_checkpoint:
        raise ValueError("--teacher-checkpoint is required when distillation is enabled")
    if args.distill_mode == "local" and not args.anchor_checkpoint:
        raise ValueError("--anchor-checkpoint is required for --distill-mode local")


def load_frozen_checkpoint(path, device, role):
    model, _, kind = load_checkpoint(path, map_location=device)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    print(f"loaded frozen {role}: {path} ({kind})")
    return model


def load_distillation_models(args, device):
    if not distill_enabled(args):
        return None, None
    teacher_model = load_frozen_checkpoint(args.teacher_checkpoint, device, "teacher")
    anchor_model = None
    if args.distill_mode == "local":
        anchor_model = load_frozen_checkpoint(args.anchor_checkpoint, device, "anchor")
    print(f"distill_mode={args.distill_mode}")
    print(f"distill_loss_weight={args.distill_loss_weight}")
    return teacher_model, anchor_model


def trajectory_enabled(args):
    return args.traj_distill_weight > 0.0


def parse_int_mapping(text):
    mapping = {}
    if not text.strip():
        raise ValueError("Mapping string must not be empty")
    for item in text.split(","):
        key_text, value_text = item.split(":", 1)
        mapping[int(key_text.strip())] = int(value_text.strip())
    return mapping


def parse_float_mapping(text):
    mapping = {}
    if not text.strip():
        raise ValueError("Layer weight string must not be empty")
    for item in text.split(","):
        key_text, value_text = item.split(":", 1)
        mapping[int(key_text.strip())] = float(value_text.strip())
    return mapping


def validate_trajectory_args(args):
    if not trajectory_enabled(args):
        return
    if args.model != "baseline":
        raise ValueError("Trajectory distillation is only supported for --model baseline")
    if args.backbone != "dprnn":
        raise ValueError("Trajectory distillation is only supported for --backbone dprnn")
    if not args.traj_teacher_checkpoint:
        raise ValueError("--traj-teacher-checkpoint is required when trajectory distillation is enabled")
    if distill_enabled(args):
        raise ValueError("Do not combine S25 STFT distillation with S26 trajectory distillation")


def validate_baseline_repeat_args(args):
    if args.baseline_repeat_last_block < 0:
        raise ValueError("--baseline-repeat-last-block must be >= 0")
    if args.baseline_repeat_last_block == 0:
        return
    if args.model != "baseline":
        raise ValueError("--baseline-repeat-last-block is only valid for --model baseline")
    if args.backbone != "dprnn":
        raise ValueError("--baseline-repeat-last-block is only valid for --backbone dprnn")


def validate_sti_args(args):
    if args.model != "sti":
        return
    if args.sti_num_repeats is None:
        raise ValueError("--sti-num-repeats must be explicitly set to 0, 1, or 2")
    get_sti_profile(args.sti_num_repeats)
    if args.backbone != "dprnn":
        raise ValueError("--model sti is only supported for --backbone dprnn")
    if args.num_blocks != 4:
        raise ValueError("--model sti uses exactly --num-blocks 4")
    if args.baseline_repeat_last_block != 0:
        raise ValueError(
            "Use --sti-num-repeats for --model sti; do not combine it with "
            "--baseline-repeat-last-block."
        )


def validate_local_refiner_args(args):
    if args.model != "local_sparse_refiner":
        if args.freeze_base or args.unfreeze_base_epoch != 0:
            raise ValueError(
                "--freeze-base/--unfreeze-base-epoch are only valid for "
                "--model local_sparse_refiner"
            )
        return
    if args.backbone != "dprnn":
        raise ValueError("local_sparse_refiner currently requires --backbone dprnn")
    if args.num_blocks != 4:
        raise ValueError("local_sparse_refiner requires the strong four-block B4 base")
    if args.baseline_repeat_last_block != 0:
        raise ValueError("local_sparse_refiner does not use --baseline-repeat-last-block")
    if not args.init_baseline_checkpoint and not args.init_checkpoint:
        raise ValueError(
            "local_sparse_refiner requires --init-baseline-checkpoint or "
            "--init-checkpoint"
        )
    if args.unfreeze_base_epoch < 0:
        raise ValueError("--unfreeze-base-epoch must be >= 0")
    if args.refiner_window_ms <= 0 or args.refiner_context_ms < 0:
        raise ValueError("refiner window must be positive and context non-negative")
    if not 0.0 < args.refiner_hop_ratio <= 1.0:
        raise ValueError("--refiner-hop-ratio must lie in (0, 1]")
    if not 0.0 <= args.refiner_budget <= 1.0:
        raise ValueError("--refiner-budget must lie in [0, 1]")
    if min(
        args.base_loss_weight,
        args.refine_loss_weight,
        args.residual_l1_weight,
    ) < 0:
        raise ValueError("S31 loss weights must be non-negative")


def validate_ec_sti_args(args):
    if args.model != "ec_sti":
        if args.init_sti_checkpoint:
            raise ValueError("--init-sti-checkpoint is only valid for --model ec_sti")
        return
    if args.backbone != "dprnn" or args.num_blocks != 4:
        raise ValueError("EC-STI requires --backbone dprnn --num-blocks 4")
    if args.sti_num_repeats not in {None, 2}:
        raise ValueError("EC-STI is fixed to two shared-tail repeats")
    if not args.init_sti_checkpoint and not args.init_checkpoint:
        raise ValueError("EC-STI requires --init-sti-checkpoint or --init-checkpoint")
    if args.init_sti_checkpoint and args.init_checkpoint:
        raise ValueError("Choose only one of --init-sti-checkpoint and --init-checkpoint")
    if args.ec_sti_gate_only_epochs < 0:
        raise ValueError("--ec-sti-gate-only-epochs must be >= 0")
    if args.ec_sti_gate_lr <= 0:
        raise ValueError("--ec-sti-gate-lr must be positive")
    if args.ec_sti_gain_loss_weight < 0 or args.ec_sti_gain_loss_beta <= 0:
        raise ValueError("EC-STI gain loss weight/beta must be non-negative/positive")
    if args.ec_sti_alpha_range < 0:
        raise ValueError("--ec-sti-alpha-range must be non-negative")


def validate_ecsi_args(args):
    if args.model != "ecsi":
        if args.ecsi_init_from_b4 or args.ecsi_init_from_baseline:
            raise ValueError("ECSI initialization is only valid for --model ecsi")
        if args.validate_before_training:
            raise ValueError("--validate-before-training currently requires --model ecsi")
        if (
            args.ecsi_anchor_checkpoint
            or args.ecsi_easy_anchor_loss_weight != 0.0
            or args.ecsi_global_anchor_loss_weight != 0.0
        ):
            raise ValueError("ECSI anchor options are only valid for --model ecsi")
        return
    if args.backbone != "dprnn" or args.num_blocks != 3:
        raise ValueError("ECSI requires --backbone dprnn --num-blocks 3")
    if args.ecsi_aux_loss_weight != 0.0:
        raise ValueError("S33-A reserves --ecsi-aux-loss-weight but requires 0.0")
    if not (
        0.0
        < args.ecsi_update_scale_min
        < args.ecsi_update_scale_init
        < args.ecsi_update_scale_max
    ):
        raise ValueError(
            "ECSI update scale requires "
            "0 < --ecsi-update-scale-min < --ecsi-update-scale-init "
            "< --ecsi-update-scale-max"
        )
    if args.ecsi_error_loss_weight < 0:
        raise ValueError("--ecsi-error-loss-weight must be >= 0")
    if not 0.0 <= args.ecsi_hard_error_q <= 1.0:
        raise ValueError("--ecsi-hard-error-q must be in [0, 1]")
    if args.ecsi_calibration_hidden <= 0:
        raise ValueError("--ecsi-calibration-hidden must be positive")
    if any(
        value < 0.0
        for value in (
            args.ecsi_hard_loss_weight,
            args.ecsi_update_budget_weight,
            args.ecsi_low_error_identity_weight,
            args.ecsi_hard_gate_margin,
        )
    ):
        raise ValueError("ECSI S33-B loss weights and gate margin must be non-negative")
    if not 0.0 <= args.ecsi_final_consistency_lambda <= 1.0:
        raise ValueError("--ecsi-final-consistency-lambda must be in [0, 1]")
    if args.ecsi_consistency_warmup_epochs < 0:
        raise ValueError("--ecsi-consistency-warmup-epochs must be >= 0")
    if args.ecsi_freeze_trunk_epochs < 0:
        raise ValueError("--ecsi-freeze-trunk-epochs must be >= 0")
    if args.ecsi_difficulty_chunk_frames <= 0:
        raise ValueError("--ecsi-difficulty-chunk-frames must be positive")
    if not 0.0 <= args.ecsi_hard_ratio <= 1.0:
        raise ValueError("--ecsi-hard-ratio must be in [0, 1]")
    if not 0.0 <= args.ecsi_easy_ratio <= 1.0:
        raise ValueError("--ecsi-easy-ratio must be in [0, 1]")
    if args.ecsi_hard_ratio + args.ecsi_easy_ratio > 1.0 + 1e-8:
        raise ValueError("ECSI hard and easy ratios must sum to at most 1")
    if args.ecsi_comp_aux_interval < 1:
        raise ValueError("--ecsi-comp-aux-interval must be >= 1")
    if args.debug_ecsi_mechanism_batches < 0:
        raise ValueError("--debug-ecsi-mechanism-batches must be >= 0")
    if args.ecsi_anchor_interval < 1:
        raise ValueError("--ecsi-anchor-interval must be >= 1")
    if (
        args.ecsi_easy_anchor_loss_weight < 0.0
        or args.ecsi_global_anchor_loss_weight < 0.0
    ):
        raise ValueError("ECSI anchor loss weights must be non-negative")
    s34_nonnegative = (
        args.ecsi_hard_gain_margin,
        args.ecsi_hard_gain_loss_weight,
        args.ecsi_easy_identity_loss_weight,
        args.ecsi_gate_margin,
        args.ecsi_gate_margin_loss_weight,
        args.ecsi_comp_margin,
        args.ecsi_comp_margin_loss_weight,
        args.ecsi_update_contrast_loss_weight,
        args.ecsi_update_contrast_target_ratio,
        args.ecsi_easy_update_cap_loss_weight,
        args.ecsi_easy_update_cap_ratio,
    )
    if any(value < 0.0 for value in s34_nonnegative):
        raise ValueError("ECSI S34 margins and loss weights must be non-negative")
    if args.ecsi_init_from_b4 and args.ecsi_init_from_baseline:
        raise ValueError(
            "Choose only one of --ecsi-init-from-baseline and --ecsi-init-from-b4"
        )
    if (
        not args.ecsi_init_from_b4
        and not args.ecsi_init_from_baseline
        and not args.init_checkpoint
        and not args.resume_checkpoint
    ):
        print("ECSI starts from random initialization (no baseline checkpoint)")


def validate_srssn_ecsi_args(args):
    if args.model != "srssn_ecsi":
        return
    if args.backbone != "dprnn":
        raise ValueError("SRSSN-ECSI is currently supported for --backbone dprnn")
    if args.num_speakers != 2:
        raise ValueError("SRSSN-ECSI requires --num-speakers 2")
    if args.srssn_ecsi_hidden_channels <= 0:
        raise ValueError("--srssn-ecsi-hidden-channels must be positive")
    if args.srssn_ecsi_control_mode not in {"cscc", "self_calibration"}:
        raise ValueError("Unknown --srssn-ecsi-control-mode")
    if args.srssn_selfcal_target_params < 0:
        raise ValueError("--srssn-selfcal-target-params must be non-negative")
    if not 0.0 <= args.srssn_selfcal_param_tolerance <= 1.0:
        raise ValueError(
            "--srssn-selfcal-param-tolerance must be in [0, 1]"
        )
    if args.srssn_ecsi_kernel_size <= 0:
        raise ValueError("--srssn-ecsi-kernel-size must be positive")
    if (
        args.srssn_ecsi_control_mode == "self_calibration"
        and args.srssn_ecsi_kernel_size % 2 == 0
    ):
        raise ValueError(
            "SelfCal requires --srssn-ecsi-kernel-size to be odd"
        )
    if not (
        0.0
        < args.srssn_ecsi_update_scale_min
        < args.srssn_ecsi_update_scale_init
        < args.srssn_ecsi_update_scale_max
    ):
        raise ValueError(
            "SRSSN-ECSI update scale requires "
            "0 < min < init < max"
        )
    if args.srssn_ecsi_lr <= 0:
        raise ValueError("--srssn-ecsi-lr must be positive")
    partial_unfreeze = srssn_ecsi_partial_unfreeze_enabled(args)
    if args.srssn_ecsi_unfreeze_refine_tail_blocks < 0:
        raise ValueError("--srssn-ecsi-unfreeze-refine-tail-blocks must be >= 0")
    if args.srssn_ecsi_unfreeze_refine_tail_epoch != -1 and args.srssn_ecsi_unfreeze_refine_tail_epoch < 1:
        raise ValueError("--srssn-ecsi-unfreeze-refine-tail-epoch must be -1 or >= 1")
    if args.srssn_ecsi_refine_tail_lr < 0:
        raise ValueError("--srssn-ecsi-refine-tail-lr must be non-negative")
    if args.srssn_ecsi_refine_tail_weight_decay < 0:
        raise ValueError("--srssn-ecsi-refine-tail-weight-decay must be non-negative")
    if partial_unfreeze and not args.srssn_ecsi_freeze_srssn:
        raise ValueError("S39-C partial unfreeze requires --srssn-ecsi-freeze-srssn")
    if args.srssn_ecsi_unfreeze_refine_tail_epoch >= 1 and args.srssn_ecsi_unfreeze_refine_tail_blocks <= 0:
        raise ValueError(
            "--srssn-ecsi-unfreeze-refine-tail-blocks must be positive "
            "when --srssn-ecsi-unfreeze-refine-tail-epoch is enabled"
        )
    if args.srssn_ecsi_unfreeze_refine_tail_blocks > 0 and args.srssn_ecsi_unfreeze_refine_tail_epoch < 1:
        raise ValueError(
            "--srssn-ecsi-unfreeze-refine-tail-epoch must be >= 1 "
            "when --srssn-ecsi-unfreeze-refine-tail-blocks is positive"
        )


def validate_srssn_tailft_args(args):
    if not getattr(args, "srssn_tailft_enable", False):
        return
    if args.model != "srssn":
        raise ValueError("--srssn-tailft-enable is only valid for --model srssn")
    if args.srssn_tailft_unfreeze_epoch < 1:
        raise ValueError("--srssn-tailft-unfreeze-epoch must be >= 1")
    if args.srssn_tailft_unfreeze_blocks <= 0:
        raise ValueError("--srssn-tailft-unfreeze-blocks must be positive")
    if args.srssn_tailft_lr < 0:
        raise ValueError("--srssn-tailft-lr must be non-negative")
    if args.srssn_tailft_weight_decay < 0:
        raise ValueError("--srssn-tailft-weight-decay must be non-negative")


def srssn_tailft_enabled(args):
    return getattr(args, "model", None) == "srssn" and bool(
        getattr(args, "srssn_tailft_enable", False)
    )


def srssn_ecsi_partial_unfreeze_enabled(args):
    return (
        getattr(args, "model", None) == "srssn_ecsi"
        and int(getattr(args, "srssn_ecsi_unfreeze_refine_tail_epoch", -1)) >= 1
        and int(getattr(args, "srssn_ecsi_unfreeze_refine_tail_blocks", 0)) > 0
    )


def ecsi_s34_enabled(args):
    return args.model == "ecsi" and (
        args.debug_ecsi_mechanism
        or args.ecsi_hard_gain_loss_weight > 0.0
        or args.ecsi_easy_identity_loss_weight > 0.0
        or args.ecsi_gate_margin_loss_weight > 0.0
        or args.ecsi_comp_margin_loss_weight > 0.0
        or args.ecsi_update_contrast_loss_weight > 0.0
        or args.ecsi_easy_update_cap_loss_weight > 0.0
    )


def ecsi_anchor_enabled(args):
    return args.model == "ecsi" and bool(args.ecsi_anchor_checkpoint)


def load_ecsi_anchor_model(args, device):
    if not ecsi_anchor_enabled(args):
        return None
    anchor_model, _, anchor_kind = load_checkpoint(
        args.ecsi_anchor_checkpoint,
        map_location=device,
    )
    if anchor_kind != "ecsi":
        raise ValueError(f"ECSI anchor checkpoint must be ecsi, got {anchor_kind}")
    anchor_model.to(device)
    anchor_model.eval()
    for parameter in anchor_model.parameters():
        parameter.requires_grad_(False)
    print(f"loaded frozen ECSI anchor teacher from {args.ecsi_anchor_checkpoint}")
    print(f"ecsi_anchor_interval={args.ecsi_anchor_interval}")
    print(f"ecsi_easy_anchor_loss_weight={args.ecsi_easy_anchor_loss_weight}")
    print(f"ecsi_global_anchor_loss_weight={args.ecsi_global_anchor_loss_weight}")
    return anchor_model


def normalize_local_refiner_legacy_args(args):
    """Map the established two-stage CLI names onto the S31 interface.

    This compatibility path is intentionally limited to local_sparse_refiner.
    New S31 arguments remain authoritative when they are explicitly non-default.
    """
    args.local_base_unfreeze_scope = "all"
    messages = []
    if args.model != "local_sparse_refiner":
        return messages

    if args.freeze_coarse_epochs > 0:
        if args.freeze_base and args.unfreeze_base_epoch > 0:
            raise ValueError(
                "Do not combine --freeze-coarse-epochs with an explicit "
                "--freeze-base/--unfreeze-base-epoch schedule for S31."
            )
        args.freeze_base = True
        if args.unfreeze_base_epoch == 0:
            # The legacy schedule freezes epochs 1..N and unfreezes at N + 1.
            args.unfreeze_base_epoch = args.freeze_coarse_epochs + 1
        args.local_base_unfreeze_scope = args.coarse_unfreeze_scope
        messages.append(
            "S31 compatibility: --freeze-coarse-epochs "
            f"{args.freeze_coarse_epochs} -> freeze complete B4 through epoch "
            f"{args.freeze_coarse_epochs}, then unfreeze "
            f"{args.local_base_unfreeze_scope} at epoch {args.unfreeze_base_epoch}"
        )

    if args.base_loss_weight == 0.0 and args.coarse_loss_weight != 1.0:
        args.base_loss_weight = args.coarse_loss_weight
        messages.append(
            "S31 compatibility: --coarse-loss-weight mapped to "
            f"--base-loss-weight={args.base_loss_weight}"
        )

    if args.base_learning_rate is None and args.coarse_lr is not None:
        messages.append(
            "S31 compatibility: --coarse-lr is used as the B4 base learning rate"
        )
    return messages


def load_trajectory_teacher_and_hooks(args, model, cfg, device):
    if not trajectory_enabled(args):
        return None, None, None, None

    teacher_model, teacher_cfg, teacher_kind = load_checkpoint(
        args.traj_teacher_checkpoint,
        map_location=device,
    )
    if teacher_kind != "baseline":
        raise ValueError(f"Trajectory teacher must be baseline, got {teacher_kind}")
    if teacher_cfg.backbone != "dprnn":
        raise ValueError(f"Trajectory teacher must use dprnn, got {teacher_cfg.backbone}")
    teacher_model.to(device)
    teacher_model.eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad_(False)

    student_path, student_blocks = find_block_container(model.separator, cfg.num_blocks)
    teacher_path, teacher_blocks = find_block_container(
        teacher_model.separator,
        teacher_cfg.num_blocks,
    )
    student_hook = TrajectoryHook(student_blocks, detach=False)
    teacher_hook = TrajectoryHook(teacher_blocks, detach=True)
    student_hook.register()
    teacher_hook.register()

    mapping = parse_int_mapping(args.traj_map)
    weights = parse_float_mapping(args.traj_layer_weights)
    for student_block, teacher_block in mapping.items():
        if student_block < 1 or student_block > cfg.num_blocks:
            raise ValueError(f"Student trajectory block out of range: {student_block}")
        if teacher_block < 1 or teacher_block > teacher_cfg.num_blocks:
            raise ValueError(f"Teacher trajectory block out of range: {teacher_block}")

    print(f"loaded frozen trajectory teacher: {args.traj_teacher_checkpoint} ({teacher_kind})")
    print(f"student trajectory block container: separator.{student_path}")
    print(f"teacher trajectory block container: separator.{teacher_path}")
    print(f"traj_map={mapping}")
    print(f"traj_layer_weights={weights}")
    print(f"traj_distill_weight={args.traj_distill_weight}")
    return teacher_model, student_hook, teacher_hook, (mapping, weights)


def global_gradient_norm(parameters):
    norms = [
        parameter.grad.detach().float().norm(2)
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not norms:
        return torch.tensor(0.0)
    return torch.stack(norms).norm(2)


def gradients_are_finite(parameters):
    return all(
        torch.isfinite(parameter.grad).all().item()
        for parameter in parameters
        if parameter.grad is not None
    )


def srssn_refine_tail_param_names(model, num_blocks: int, option_name: str):
    if int(num_blocks) <= 0:
        return []
    refine_separator = getattr(model, "refine_separator", None)
    blocks = getattr(refine_separator, "blocks", None)
    if blocks is None:
        raise RuntimeError("SRSSN refine-tail fine-tuning requires refine_separator.blocks")
    if int(num_blocks) > len(blocks):
        raise ValueError(
            f"{option_name} exceeds "
            f"available refine DPRNN blocks ({len(blocks)})"
        )
    first_tail_index = len(blocks) - int(num_blocks)
    prefixes = [
        f"refine_separator.blocks.{index}."
        for index in range(first_tail_index, len(blocks))
    ]
    return [
        name
        for name, _ in model.named_parameters()
        if any(name.startswith(prefix) for prefix in prefixes)
    ]


def srssn_ecsi_refine_tail_param_names(model, num_blocks: int):
    return srssn_refine_tail_param_names(
        model,
        num_blocks,
        "--srssn-ecsi-unfreeze-refine-tail-blocks",
    )


def srssn_tailft_param_names(model, num_blocks: int):
    return srssn_refine_tail_param_names(
        model,
        num_blocks,
        "--srssn-tailft-unfreeze-blocks",
    )


def set_srssn_ecsi_trainable_state(model, refine_tail_param_names=None):
    refine_tail_param_names = set(refine_tail_param_names or [])
    for name, parameter in model.named_parameters():
        if name.startswith("ecsi_block."):
            parameter.requires_grad_(True)
        elif name in refine_tail_param_names:
            parameter.requires_grad_(True)
        else:
            parameter.requires_grad_(False)


def set_srssn_tailft_trainable_state(model, tailft_param_names=None):
    tailft_param_names = set(tailft_param_names or [])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in tailft_param_names)


def set_optimizer_group_lr(optimizer, group_name, lr):
    found = False
    for group in optimizer.param_groups:
        if group.get("name") == group_name:
            group["lr"] = lr
            found = True
    if not found:
        raise RuntimeError(f"Optimizer is missing parameter group: {group_name}")


def configure_srssn_ecsi_partial_unfreeze_for_epoch(model, optimizer, args, epoch):
    if args.model != "srssn_ecsi" or not args.srssn_ecsi_freeze_srssn:
        return {
            "partial_unfreeze_enabled": False,
            "refine_tail_active": False,
            "refine_tail_lr": 0.0,
        }
    partial_enabled = srssn_ecsi_partial_unfreeze_enabled(args)
    tail_names = set(getattr(args, "srssn_ecsi_refine_tail_param_names", []))
    tail_active = partial_enabled and epoch >= args.srssn_ecsi_unfreeze_refine_tail_epoch
    set_srssn_ecsi_trainable_state(model, tail_names if tail_active else [])
    if partial_enabled:
        set_optimizer_group_lr(
            optimizer,
            "refine_tail",
            args.srssn_ecsi_refine_tail_lr if tail_active else 0.0,
        )
    return {
        "partial_unfreeze_enabled": partial_enabled,
        "refine_tail_active": tail_active,
        "refine_tail_lr": args.srssn_ecsi_refine_tail_lr if tail_active else 0.0,
    }


def configure_srssn_tailft_for_epoch(model, optimizer, args, epoch):
    if not srssn_tailft_enabled(args):
        return {
            "tailft_enabled": False,
            "tailft_active": False,
            "tailft_lr": 0.0,
        }
    tail_names = set(getattr(args, "srssn_tailft_param_names", []))
    tail_active = epoch >= args.srssn_tailft_unfreeze_epoch
    set_srssn_tailft_trainable_state(model, tail_names if tail_active else [])
    set_optimizer_group_lr(
        optimizer,
        "tailft",
        args.srssn_tailft_lr if tail_active else 0.0,
    )
    return {
        "tailft_enabled": True,
        "tailft_active": tail_active,
        "tailft_lr": args.srssn_tailft_lr if tail_active else 0.0,
    }


def srssn_tailft_parameter_state(model, tailft_param_names=None):
    tailft_param_names = set(tailft_param_names or [])
    state = {
        "tailft_params": 0,
        "tailft_trainable_params": 0,
        "forbidden_srssn_trainable_params": 0,
        "tailft_grad_param_count": 0,
        "forbidden_srssn_grad_param_count": 0,
    }
    for name, parameter in model.named_parameters():
        is_tail = name in tailft_param_names
        if is_tail:
            state["tailft_params"] += parameter.numel()
            if parameter.requires_grad:
                state["tailft_trainable_params"] += parameter.numel()
        elif parameter.requires_grad:
            state["forbidden_srssn_trainable_params"] += parameter.numel()
        if (
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all().item()
            and parameter.grad.abs().sum().item() > 0
        ):
            if is_tail:
                state["tailft_grad_param_count"] += 1
            else:
                state["forbidden_srssn_grad_param_count"] += 1
    return state


def guard_srssn_tailft(model, tailft_param_names=None, require_tailft_trainable=False):
    state = srssn_tailft_parameter_state(model, tailft_param_names)
    if state["forbidden_srssn_trainable_params"] > 0:
        raise RuntimeError(
            "SRSSN tailFT guard failed: forbidden_srssn_trainable_params="
            f"{state['forbidden_srssn_trainable_params']}"
        )
    if state["forbidden_srssn_grad_param_count"] > 0:
        raise RuntimeError(
            "SRSSN tailFT guard failed: forbidden_srssn_grad_param_count="
            f"{state['forbidden_srssn_grad_param_count']}"
        )
    if require_tailft_trainable and state["tailft_trainable_params"] == 0:
        raise RuntimeError(
            "SRSSN tailFT guard failed: tailft_trainable_params=0 after unfreeze epoch"
        )
    return state


def srssn_ecsi_parameter_state(model, refine_tail_param_names=None):
    refine_tail_param_names = set(refine_tail_param_names or [])
    state = model.parameter_breakdown()
    state.update(
        {
            "refine_tail_params": 0,
            "refine_tail_trainable_params": 0,
            "forbidden_srssn_trainable_params": 0,
            "srssn_grad_param_count": 0,
            "ecsi_grad_param_count": 0,
            "refine_tail_grad_param_count": 0,
            "forbidden_srssn_grad_param_count": 0,
        }
    )
    for name, parameter in model.named_parameters():
        if name.startswith("ecsi_block."):
            if (
                parameter.grad is not None
                and torch.isfinite(parameter.grad).all().item()
                and parameter.grad.abs().sum().item() > 0
            ):
                state["ecsi_grad_param_count"] += 1
            continue
        is_tail = name in refine_tail_param_names
        if is_tail:
            state["refine_tail_params"] += parameter.numel()
            if parameter.requires_grad:
                state["refine_tail_trainable_params"] += parameter.numel()
        elif parameter.requires_grad:
            state["forbidden_srssn_trainable_params"] += parameter.numel()
        if (
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all().item()
            and parameter.grad.abs().sum().item() > 0
        ):
            state["srssn_grad_param_count"] += 1
            if is_tail:
                state["refine_tail_grad_param_count"] += 1
            else:
                state["forbidden_srssn_grad_param_count"] += 1
    return state


def srssn_ecsi_grad_param_counts(model, refine_tail_param_names=None):
    counts = {
        "srssn_grad_param_count": 0,
        "ecsi_grad_param_count": 0,
        "refine_tail_grad_param_count": 0,
        "forbidden_srssn_grad_param_count": 0,
    }
    if not hasattr(model, "ecsi_block") or not hasattr(model, "set_srssn_trainable"):
        return counts
    state = srssn_ecsi_parameter_state(model, refine_tail_param_names)
    for key in counts:
        counts[key] = state[key]
    return counts


def guard_srssn_ecsi_freeze(
    model,
    freeze_srssn: bool,
    refine_tail_param_names=None,
    partial_unfreeze_enabled: bool = False,
    require_refine_tail_trainable: bool = False,
):
    if not freeze_srssn:
        return srssn_ecsi_parameter_state(model, refine_tail_param_names)
    breakdown = srssn_ecsi_parameter_state(model, refine_tail_param_names)
    if not partial_unfreeze_enabled and breakdown["srssn_trainable"] > 0:
        raise RuntimeError(
            "SRSSN-ECSI freeze guard failed: "
            f"srssn_trainable_params={breakdown['srssn_trainable']} "
            "while --srssn-ecsi-freeze-srssn=True"
        )
    if partial_unfreeze_enabled and breakdown["forbidden_srssn_trainable_params"] > 0:
        raise RuntimeError(
            "SRSSN-ECSI partial unfreeze guard failed: "
            "forbidden_srssn_trainable_params="
            f"{breakdown['forbidden_srssn_trainable_params']}"
        )
    if breakdown["forbidden_srssn_grad_param_count"] > 0:
        raise RuntimeError(
            "SRSSN-ECSI partial unfreeze guard failed: "
            "forbidden_srssn_grad_param_count="
            f"{breakdown['forbidden_srssn_grad_param_count']}"
        )
    if require_refine_tail_trainable and breakdown["refine_tail_trainable_params"] == 0:
        raise RuntimeError(
            "SRSSN-ECSI partial unfreeze guard failed: "
            "refine_tail_trainable_params=0 after unfreeze epoch"
        )
    return breakdown


def update_scaler_after_skipped_step(scaler):
    if scaler.is_enabled():
        scaler.update(new_scale=max(float(scaler.get_scale()) * 0.5, 1.0))
    else:
        scaler.update()


def amp_optimizer_step(
    model,
    optimizer,
    scaler,
    grad_clip_norm,
    refine_tail_param_names=None,
    tailft_param_names=None,
):
    """Unscale, validate and optionally clip gradients before one optimizer step."""
    scaler.unscale_(optimizer)
    srssn_ecsi_grad_counts = srssn_ecsi_grad_param_counts(
        model,
        refine_tail_param_names,
    )
    tailft_grad_counts = {}
    if tailft_param_names:
        tailft_state = srssn_tailft_parameter_state(model, tailft_param_names)
        tailft_grad_counts = {
            "tailft_grad_param_count": tailft_state["tailft_grad_param_count"],
            "tailft_forbidden_srssn_grad_param_count": tailft_state[
                "forbidden_srssn_grad_param_count"
            ],
        }
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    grad_norm = global_gradient_norm(parameters)
    finite = bool(torch.isfinite(grad_norm).item()) and gradients_are_finite(
        parameters
    )
    if not finite:
        optimizer.zero_grad(set_to_none=True)
        update_scaler_after_skipped_step(scaler)
        return {
            "grad_norm_before_clip": float(grad_norm.detach()),
            "optimizer_step_skipped": True,
            **srssn_ecsi_grad_counts,
            **tailft_grad_counts,
        }

    if grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=grad_clip_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return {
        "grad_norm_before_clip": float(grad_norm.detach()),
        "optimizer_step_skipped": False,
        **srssn_ecsi_grad_counts,
        **tailft_grad_counts,
    }


def train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    args,
    teacher_model=None,
    distill_teacher_model=None,
    distill_anchor_model=None,
    traj_teacher_model=None,
    student_traj_hook=None,
    teacher_traj_hook=None,
    trajectory_config=None,
    ecsi_anchor_model=None,
):
    epoch_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    if teacher_model is not None:
        teacher_model.eval()
    if distill_teacher_model is not None:
        distill_teacher_model.eval()
    if distill_anchor_model is not None:
        distill_anchor_model.eval()
    if ecsi_anchor_model is not None:
        ecsi_anchor_model.eval()
    total = 0.0
    main_total = 0.0
    count = 0
    teacher_count = 0
    teacher_loss_total = 0.0
    teacher_active_total = 0.0
    teacher_gap_active_total = 0.0
    distill_count = 0
    distill_loss_total = 0.0
    distill_active_total = 0.0
    distill_gap_active_total = 0.0
    distill_gap_all_total = 0.0
    traj_count = 0
    traj_loss_total = 0.0
    traj_cos_block3_total = 0.0
    traj_cos_block4_total = 0.0
    easr_count = 0
    easr_gate_bce_total = 0.0
    easr_gate_mean_total = 0.0
    easr_gate_positive_total = 0.0
    easr_budget_total = 0.0
    easr_mix_total = 0.0
    easr_residual_ratio_total = 0.0
    easr_error_capture_total = 0.0
    easr_soft_coverage_total = 0.0
    local_refiner_count = 0
    local_refiner_base_loss_total = 0.0
    local_refiner_final_loss_total = 0.0
    local_refiner_residual_l1_total = 0.0
    local_refiner_residual_ratio_total = 0.0
    srssn_ecsi_count = 0
    srssn_ecsi_update_ratio_total = 0.0
    srssn_ecsi_update_scale_total = 0.0
    srssn_ecsi_all_finite = True
    srssn_ecsi_srssn_grad_param_count = 0
    srssn_ecsi_ecsi_grad_param_count = 0
    srssn_ecsi_refine_tail_grad_param_count = 0
    srssn_ecsi_forbidden_srssn_grad_param_count = 0
    tailft_grad_param_count = 0
    tailft_forbidden_srssn_grad_param_count = 0
    ec_sti_values = {key: [] for key in ("a1", "a2", "p1", "p2", "t1", "t2", "u1", "u2")}
    ec_sti_gain_loss_total = 0.0
    ecsi_diag_totals = {}
    ecsi_diag_counts = {}
    ecsi_all_finite = True
    ecsi_count = 0
    ecsi_waveform_loss_total = 0.0
    ecsi_error_loss_total = 0.0
    ecsi_total_loss_total = 0.0
    ecsi_s34_totals = {key: 0.0 for key in S34_STAT_KEYS}
    ecsi_s34_count = 0
    ecsi_anchor_count = 0
    ecsi_easy_anchor_loss_total = 0.0
    ecsi_global_anchor_loss_total = 0.0
    debug_ecsi_mechanism_prints = 0
    debug_easr_prints = 0
    examples_seen = 0
    optimizer_steps = 0
    optimizer_steps_skipped = 0
    grad_norm_total = 0.0
    grad_norm_count = 0
    pending_accumulation = 0
    optimizer.zero_grad(set_to_none=True)
    loader_len = len(loader)
    for mixture, target in loader:
        non_blocking = device.type == "cuda" and bool(args.pin_memory)
        mixture = mixture.to(device, non_blocking=non_blocking)
        target = target.to(device, non_blocking=non_blocking)
        examples_seen += int(mixture.size(0))
        with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
            if args.model == "ecsi":
                mechanism_active = ecsi_s34_enabled(args)
                anchor_active = ecsi_anchor_model is not None
                anchor_due = (
                    anchor_active
                    and count % args.ecsi_anchor_interval == 0
                )
                comp_aux_active = (
                    args.ecsi_comp_margin_loss_weight > 0.0
                    and count % args.ecsi_comp_aux_interval == 0
                )
                output = model(
                    mixture,
                    return_diagnostics=True,
                    return_stage_waveforms=mechanism_active or anchor_due,
                    return_ecsi_cache=comp_aux_active,
                )
                estimate = output["final"]
                waveform_loss = pit_si_snr_loss(estimate, target)
                error_loss = output["error_loss"]
                if args.ecsi_ablation == "no_error_map":
                    error_loss = error_loss.detach() * 0.0
                update_budget_loss = output["update_budget_loss"]
                low_error_identity_loss = output["low_error_identity_loss"]
                hard_error_activation_reward = output[
                    "hard_error_activation_reward"
                ]
                hard_gate_margin_loss = output["hard_gate_margin_loss"]
                loss = (
                    waveform_loss
                    + args.ecsi_error_loss_weight * error_loss
                    + args.ecsi_update_budget_weight * update_budget_loss
                    + args.ecsi_low_error_identity_weight
                    * low_error_identity_loss
                    + args.ecsi_hard_loss_weight
                    * hard_error_activation_reward
                    + args.ecsi_hard_loss_weight * hard_gate_margin_loss
                )
                if mechanism_active:
                    no_comp_waveform = None
                    if comp_aux_active:
                        cache = tuple(
                            item.detach() if torch.is_tensor(item) else item
                            for item in output["_ecsi_cache"]
                        )
                        with torch.no_grad():
                            no_comp_waveform = model.forward_from_ecsi_cache(
                                cache,
                                competition_override=False,
                            )
                    s34_stats = ecsi_mechanism_losses(
                        coarse_waveform=output["before_ecsi"],
                        final_waveform=estimate,
                        target_waveform=target,
                        diagnostics=output["diagnostics"],
                        chunk_frames=args.ecsi_difficulty_chunk_frames,
                        encoder_stride=args.coarse_stride,
                        hard_ratio=args.ecsi_hard_ratio,
                        easy_ratio=args.ecsi_easy_ratio,
                        hard_gain_margin=args.ecsi_hard_gain_margin,
                        gate_margin=args.ecsi_gate_margin,
                        comp_margin=args.ecsi_comp_margin,
                        update_contrast_target_ratio=(
                            args.ecsi_update_contrast_target_ratio
                        ),
                        easy_update_cap_ratio=args.ecsi_easy_update_cap_ratio,
                        no_comp_waveform=no_comp_waveform,
                    )
                    loss = (
                        loss
                        + args.ecsi_hard_gain_loss_weight
                        * s34_stats["hard_gain_loss"]
                        + args.ecsi_easy_identity_loss_weight
                        * s34_stats["easy_identity_loss"]
                        + args.ecsi_gate_margin_loss_weight
                        * s34_stats["gate_margin_loss"]
                        + args.ecsi_comp_margin_loss_weight
                        * s34_stats["comp_margin_loss"]
                        + args.ecsi_update_contrast_loss_weight
                        * s34_stats["update_contrast_loss"]
                        + args.ecsi_easy_update_cap_loss_weight
                        * s34_stats["easy_update_cap_loss"]
                    )
                    if (
                        args.debug_ecsi_mechanism
                        and debug_ecsi_mechanism_prints
                        < args.debug_ecsi_mechanism_batches
                    ):
                        print(
                            "ECSI S34 debug: "
                            f"batch={count} mixture={tuple(mixture.shape)} "
                            f"coarse={tuple(output['before_ecsi'].shape)} "
                            f"final={tuple(estimate.shape)} "
                            "hard_ratio="
                            f"{float(s34_stats['hard_region_ratio'].detach()):.4f} "
                            "easy_ratio="
                            f"{float(s34_stats['easy_region_ratio'].detach()):.4f} "
                            "hard_gain_loss="
                            f"{float(s34_stats['hard_gain_loss'].detach()):.6f} "
                            "easy_identity_loss="
                            f"{float(s34_stats['easy_identity_loss'].detach()):.6f} "
                            "gate_margin_loss="
                            f"{float(s34_stats['gate_margin_loss'].detach()):.6f} "
                            "comp_margin_loss="
                            f"{float(s34_stats['comp_margin_loss'].detach()):.6f} "
                            "update_contrast_loss="
                            f"{float(s34_stats['update_contrast_loss'].detach()):.6f} "
                            "easy_update_cap_loss="
                            f"{float(s34_stats['easy_update_cap_loss'].detach()):.6f}"
                        )
                        debug_ecsi_mechanism_prints += 1
                else:
                    s34_stats = zero_s34_stats(waveform_loss)
                    s34_stats["update_contrast_target_ratio"] = (
                        waveform_loss.new_tensor(
                            args.ecsi_update_contrast_target_ratio
                        )
                    )
                    s34_stats["easy_update_cap_ratio"] = waveform_loss.new_tensor(
                        args.ecsi_easy_update_cap_ratio
                    )
                for key in S34_STAT_KEYS:
                    ecsi_s34_totals[key] += float(s34_stats[key].detach())
                ecsi_s34_count += 1
                if anchor_due:
                    with torch.inference_mode():
                        teacher_estimate = ecsi_anchor_model(mixture)
                    teacher_estimate = teacher_estimate.detach()
                    with torch.amp.autocast("cuda", enabled=False):
                        anchor_stats = ecsi_anchor_losses(
                            coarse_waveform=output["before_ecsi"].float(),
                            final_student=estimate.float(),
                            final_teacher=teacher_estimate.float(),
                            target_waveform=target.float(),
                            chunk_frames=args.ecsi_difficulty_chunk_frames,
                            encoder_stride=args.coarse_stride,
                            hard_ratio=args.ecsi_hard_ratio,
                            easy_ratio=args.ecsi_easy_ratio,
                        )
                    loss = (
                        loss
                        + args.ecsi_easy_anchor_loss_weight
                        * anchor_stats["easy_anchor_loss"]
                        + args.ecsi_global_anchor_loss_weight
                        * anchor_stats["global_anchor_loss"]
                    )
                    ecsi_easy_anchor_loss_total += float(
                        anchor_stats["easy_anchor_loss"].detach()
                    )
                    ecsi_global_anchor_loss_total += float(
                        anchor_stats["global_anchor_loss"].detach()
                    )
                    ecsi_anchor_count += 1
                main_total += float(waveform_loss.detach())
                ecsi_waveform_loss_total += float(waveform_loss.detach())
                ecsi_error_loss_total += float(error_loss.detach())
                ecsi_total_loss_total += float(loss.detach())
                ecsi_count += 1
                diagnostics = output["diagnostics"]
                for iteration_index, iteration in enumerate(diagnostics):
                    for key, value in iteration.items():
                        if key.startswith("_"):
                            continue
                        if key == "finite":
                            ecsi_all_finite = ecsi_all_finite and bool(value)
                            continue
                        if value.numel() != 1:
                            continue
                        if (
                            key == "final_consistency_error"
                            and iteration_index != len(diagnostics) - 1
                        ):
                            continue
                        ecsi_diag_totals[key] = ecsi_diag_totals.get(key, 0.0) + float(value)
                        ecsi_diag_counts[key] = ecsi_diag_counts.get(key, 0) + 1
            elif args.model == "ec_sti":
                use_gain_targets = args.ec_sti_conditioning == "state_error"
                output = model(
                    mixture,
                    return_ec_sti_stats=True,
                    target=target if use_gain_targets else None,
                    compute_gain_targets=use_gain_targets,
                )
                estimate = output["final"]
                loss = pit_si_snr_loss(estimate, target)
                if use_gain_targets:
                    gain_prediction_loss = ec_sti_gain_prediction_loss(
                        output, beta=args.ec_sti_gain_loss_beta
                    )
                    loss = loss + args.ec_sti_gain_loss_weight * gain_prediction_loss
                    ec_sti_gain_loss_total += float(gain_prediction_loss.detach())
                for key, output_key in (
                    ("a1", "alpha_repeat1"),
                    ("a2", "alpha_repeat2"),
                    ("p1", "predicted_gain_repeat1"),
                    ("p2", "predicted_gain_repeat2"),
                    ("u1", "state_update_ratio_repeat1"),
                    ("u2", "state_update_ratio_repeat2"),
                ):
                    ec_sti_values[key].append(output[output_key].detach().float().cpu())
                if use_gain_targets:
                    ec_sti_values["t1"].append(output["gain_target_repeat1"].cpu())
                    ec_sti_values["t2"].append(output["gain_target_repeat2"].cpu())
            elif args.model == "local_sparse_refiner":
                output = model(
                    mixture,
                    return_stats=True,
                    execution="dense",
                    budget=1.0,
                )
                estimate = output["final"]
                coarse = output["coarse"]
                loss_r = pit_si_snr_loss(estimate, target)
                loss_c = pit_si_snr_loss(coarse, target)
                residual_l1 = output["residual"].abs().mean()
                loss = (
                    args.refine_loss_weight * loss_r
                    + args.base_loss_weight * loss_c
                    + args.residual_l1_weight * residual_l1
                )
                local_refiner_final_loss_total += float(loss_r.detach())
                local_refiner_base_loss_total += float(loss_c.detach())
                local_refiner_residual_l1_total += float(residual_l1.detach())
                local_refiner_residual_ratio_total += float(
                    output["residual_ratio"].detach()
                )
                local_refiner_count += 1
            elif args.model == "easr":
                output = model(
                    mixture,
                    return_coarse=True,
                    return_debug=args.debug_easr and debug_easr_prints < args.debug_easr_batches,
                )
                estimate = output["final"]
                coarse = output["coarse"]
                loss_r = pit_si_snr_loss(estimate, target)
                loss_c = pit_si_snr_loss(coarse, target)
                gate_labels, gate_valid, chunk_error = make_easr_gate_labels(
                    coarse,
                    target,
                    gate_chunks=output["gate_logits"].size(-1),
                    gate_chunk_frames=args.easr_gate_chunk_frames,
                    coarse_stride=args.coarse_stride,
                    target_ratio=args.easr_target_ratio,
                )
                gate_labels = gate_labels.to(output["gate_logits"].device)
                gate_valid = gate_valid.to(output["gate_logits"].device)
                chunk_error = chunk_error.to(output["gate_logits"].device)
                gate_bce = F.binary_cross_entropy_with_logits(
                    output["gate_logits"],
                    gate_labels,
                    reduction="none",
                )
                gate_bce = (gate_bce * gate_valid).sum() / gate_valid.sum().clamp_min(1.0)
                gate_mean = (output["gate"] * gate_valid).sum() / gate_valid.sum().clamp_min(1.0)
                gate_positive = (((output["gate"] > 0.5).float() * gate_valid).sum() / gate_valid.sum().clamp_min(1.0))
                budget_loss = torch.abs(gate_mean - args.easr_target_ratio)
                mix_loss = torch.abs(estimate.sum(dim=1) - mixture.squeeze(1)).mean() / (
                    torch.abs(mixture).mean() + 1e-8
                )
                loss = (
                    args.refine_loss_weight * loss_r
                    + args.coarse_loss_weight * loss_c
                    + args.easr_gate_loss_weight * gate_bce
                    + args.easr_budget_loss_weight * budget_loss
                    + args.easr_mix_loss_weight * mix_loss
                )
                with torch.no_grad():
                    residual_ratio = output["residual_ratio"]
                    error_capture = (
                        (chunk_error * gate_labels * gate_valid).sum()
                        / (chunk_error * gate_valid).sum().clamp_min(1e-8)
                    )
                    soft_coverage = (
                        (chunk_error * output["gate"].detach() * gate_valid).sum()
                        / (chunk_error * gate_valid).sum().clamp_min(1e-8)
                    )
                if args.debug_easr and debug_easr_prints < args.debug_easr_batches:
                    has_bad = any(
                        not torch.isfinite(tensor).all()
                        for tensor in [
                            output["final"],
                            output["coarse"],
                            output["gate"],
                            output["gate_logits"],
                        ]
                    )
                    print(
                        "debug_easr "
                        f"Fmix shape={tuple(output.get('f_mix', torch.empty(0)).shape)} "
                        f"coarse latent shape={tuple(output.get('coarse_latent', torch.empty(0)).shape)} "
                        f"Z shape={tuple(output.get('z', torch.empty(0)).shape)} "
                        f"gate shape={tuple(output['gate'].shape)} "
                        f"gate min/max/mean={float(output['gate'].min()):.4f}/"
                        f"{float(output['gate'].max()):.4f}/{float(output['gate'].mean()):.4f} "
                        f"gate label positive ratio={float(gate_labels.mean()):.4f} "
                        f"residual mask min/max/mean={float(output['residual_mask'].min()):.4f}/"
                        f"{float(output['residual_mask'].max()):.4f}/{float(output['residual_mask'].mean()):.4f} "
                        f"residual ratio={float(residual_ratio):.6f} "
                        f"coarse/final waveform shape={tuple(coarse.shape)}/{tuple(estimate.shape)} "
                        f"has_nan_or_inf={has_bad}"
                    )
                    debug_easr_prints += 1
                easr_gate_bce_total += float(gate_bce.detach())
                easr_gate_mean_total += float(gate_mean.detach())
                easr_gate_positive_total += float(gate_positive.detach())
                easr_budget_total += float(budget_loss.detach())
                easr_mix_total += float(mix_loss.detach())
                easr_residual_ratio_total += float(residual_ratio.detach())
                easr_error_capture_total += float(error_capture.detach())
                easr_soft_coverage_total += float(soft_coverage.detach())
                easr_count += 1
            elif args.model == "srssn_ecsi":
                output = model(
                    mixture,
                    return_coarse=True,
                    return_diagnostics=True,
                )
                estimate = output["final"]
                coarse = output["coarse"]
                loss_r = pit_si_snr_loss(estimate, target)
                loss_c = pit_si_snr_loss(coarse, target)
                loss = (
                    args.refine_loss_weight * loss_r
                    + args.coarse_loss_weight * loss_c
                )
                diagnostics = output.get("diagnostics") or {}
                if diagnostics:
                    srssn_ecsi_update_ratio_total += float(
                        diagnostics["update_ratio"].detach()
                    )
                    srssn_ecsi_update_scale_total += float(
                        diagnostics["ecsi_update_scale"].detach()
                    )
                    srssn_ecsi_all_finite = srssn_ecsi_all_finite and bool(
                        diagnostics["finite"].detach()
                    )
                else:
                    srssn_ecsi_all_finite = False
                srssn_ecsi_count += 1
            elif is_two_stage_model(args.model):
                if (
                    args.residual_loss_weight > 0
                    and is_lite_model(args.model)
                    and args.lite_refine_domain == "waveform"
                ):
                    estimate, coarse, residual = model(
                        mixture,
                        return_coarse=True,
                        return_residual=True,
                    )
                else:
                    estimate, coarse = model(mixture, return_coarse=True)
                    residual = None
                loss_r = pit_si_snr_loss(estimate, target)
                loss_c = pit_si_snr_loss(coarse, target)
                loss = args.refine_loss_weight * loss_r + args.coarse_loss_weight * loss_c
                if residual is not None:
                    loss = loss + args.residual_loss_weight * residual_refinement_loss(
                        residual,
                        coarse,
                        target,
                    )
                if args.gain_loss_weight > 0:
                    loss_g = pit_si_snr_gain_loss(
                        estimate,
                        coarse,
                        target,
                        margin=args.gain_margin,
                    )
                    loss = loss + args.gain_loss_weight * loss_g
                if teacher_gap_enabled(args):
                    with torch.inference_mode():
                        teacher_estimate = teacher_model(mixture)
                    with torch.amp.autocast("cuda", enabled=False):
                        loss_tgec, teacher_stats = teacher_gap_exchange_loss(
                            estimate.float(),
                            coarse.float(),
                            teacher_estimate.float(),
                            target.float(),
                            n_fft=args.teacher_gap_n_fft,
                            hop_length=args.teacher_gap_hop_length,
                            win_length=args.teacher_gap_win_length,
                            mode=args.teacher_gap_mode,
                            quantile=args.teacher_gap_quantile,
                            min_gap=args.teacher_gap_min,
                        )
                    loss = loss + args.teacher_gap_loss_weight * loss_tgec
                    teacher_loss_total += float(loss_tgec.detach())
                    teacher_active_total += teacher_stats["active_fraction"]
                    teacher_gap_active_total += teacher_stats["mean_gap_active"]
                    teacher_count += 1
            else:
                if trajectory_enabled(args):
                    student_traj_hook.clear()
                estimate = model(mixture)
                loss_main = pit_si_snr_loss(estimate, target)
                loss = loss_main
                if distill_enabled(args):
                    with torch.inference_mode():
                        teacher_estimate = distill_teacher_model(mixture)
                        if args.distill_mode == "local":
                            anchor_estimate = distill_anchor_model(mixture)
                        else:
                            anchor_estimate = teacher_estimate
                    with torch.amp.autocast("cuda", enabled=False):
                        distill_loss, distill_stats = teacher_gap_distillation_loss(
                            student_estimate=estimate.float(),
                            anchor_estimate=anchor_estimate.float(),
                            teacher_estimate=teacher_estimate.float(),
                            target=target.float(),
                            mode=args.distill_mode,
                            quantile=args.distill_quantile,
                            min_gap=args.distill_min_gap,
                            n_fft=args.distill_n_fft,
                            hop_length=args.distill_hop_length,
                            win_length=args.distill_win_length,
                        )
                    loss = loss + args.distill_loss_weight * distill_loss
                    distill_loss_total += float(distill_loss.detach())
                    distill_active_total += distill_stats["active_fraction"]
                    distill_gap_active_total += distill_stats["mean_gap_active"]
                    distill_gap_all_total += distill_stats["mean_gap_all"]
                    distill_count += 1
                if trajectory_enabled(args):
                    teacher_traj_hook.clear()
                    with torch.inference_mode():
                        traj_teacher_model(mixture)
                    mapping, weights = trajectory_config
                    traj_loss, traj_stats = trajectory_distillation_loss(
                        student_traj_hook.features,
                        teacher_traj_hook.features,
                        mapping=mapping,
                        weights=weights,
                    )
                    loss = loss + args.traj_distill_weight * traj_loss
                    traj_loss_total += float(traj_loss.detach())
                    traj_cos_block3_total += float(traj_stats.get("traj_cos_block3", 0.0))
                    traj_cos_block4_total += float(traj_stats.get("traj_cos_block4", 0.0))
                    traj_count += 1
                main_total += float(loss_main.detach())
        count += 1
        reached_limit = bool(args.max_train_batches and count >= args.max_train_batches)
        reached_epoch_end = count == loader_len
        if not bool(torch.isfinite(loss.detach()).all().item()):
            optimizer.zero_grad(set_to_none=True)
            pending_accumulation = 0
            optimizer_steps_skipped += 1
            update_scaler_after_skipped_step(scaler)
            print(
                f"WARNING: non-finite loss at train_batch={count}; "
                "discarded accumulated gradients and skipped optimizer step"
            )
            if reached_limit:
                break
            continue

        scaled_loss = loss / args.accum_steps
        if not loss.requires_grad:
            total += float(loss.detach())
            if reached_limit:
                break
            continue
        scaler.scale(scaled_loss).backward()
        total += float(loss.detach())
        pending_accumulation += 1
        if (
            pending_accumulation >= args.accum_steps
            or reached_limit
            or reached_epoch_end
        ):
            step_result = amp_optimizer_step(
                model,
                optimizer,
                scaler,
                args.grad_clip_norm,
                getattr(args, "srssn_ecsi_refine_tail_param_names", []),
                getattr(args, "srssn_tailft_param_names", []),
            )
            pending_accumulation = 0
            grad_norm = step_result["grad_norm_before_clip"]
            if np.isfinite(grad_norm):
                grad_norm_total += grad_norm
                grad_norm_count += 1
            if step_result["optimizer_step_skipped"]:
                optimizer_steps_skipped += 1
                print(
                    f"WARNING: non-finite gradient at train_batch={count}; "
                    "cleared gradients and skipped optimizer step"
                )
            else:
                optimizer_steps += 1
            if args.model == "srssn_ecsi":
                srssn_ecsi_srssn_grad_param_count = max(
                    srssn_ecsi_srssn_grad_param_count,
                    int(step_result.get("srssn_grad_param_count", 0)),
                )
                srssn_ecsi_ecsi_grad_param_count = max(
                    srssn_ecsi_ecsi_grad_param_count,
                    int(step_result.get("ecsi_grad_param_count", 0)),
                )
                srssn_ecsi_refine_tail_grad_param_count = max(
                    srssn_ecsi_refine_tail_grad_param_count,
                    int(step_result.get("refine_tail_grad_param_count", 0)),
                )
                srssn_ecsi_forbidden_srssn_grad_param_count = max(
                    srssn_ecsi_forbidden_srssn_grad_param_count,
                    int(step_result.get("forbidden_srssn_grad_param_count", 0)),
                )
            if srssn_tailft_enabled(args):
                tailft_grad_param_count = max(
                    tailft_grad_param_count,
                    int(step_result.get("tailft_grad_param_count", 0)),
                )
                tailft_forbidden_srssn_grad_param_count = max(
                    tailft_forbidden_srssn_grad_param_count,
                    int(step_result.get("tailft_forbidden_srssn_grad_param_count", 0)),
                )
        if reached_limit:
            break
    epoch_seconds = time.perf_counter() - epoch_started
    peak_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    epoch_stats = {
        "main_loss": main_total / max(1, count),
        "teacher_gap_loss": teacher_loss_total / max(1, teacher_count),
        "teacher_gap_active_fraction": teacher_active_total / max(1, teacher_count),
        "teacher_gap_mean_gap_active": teacher_gap_active_total / max(1, teacher_count),
        "distill_loss": distill_loss_total / max(1, distill_count),
        "distill_active_fraction": distill_active_total / max(1, distill_count),
        "distill_mean_gap_active": distill_gap_active_total / max(1, distill_count),
        "distill_mean_gap_all": distill_gap_all_total / max(1, distill_count),
        "traj_loss": traj_loss_total / max(1, traj_count),
        "traj_cos_block3": traj_cos_block3_total / max(1, traj_count),
        "traj_cos_block4": traj_cos_block4_total / max(1, traj_count),
        "easr_gate_bce": easr_gate_bce_total / max(1, easr_count),
        "easr_gate_mean": easr_gate_mean_total / max(1, easr_count),
        "easr_gate_positive_ratio": easr_gate_positive_total / max(1, easr_count),
        "easr_budget_loss": easr_budget_total / max(1, easr_count),
        "easr_mix_loss": easr_mix_total / max(1, easr_count),
        "easr_residual_ratio": easr_residual_ratio_total / max(1, easr_count),
        "easr_error_capture_ratio": easr_error_capture_total / max(1, easr_count),
        "easr_soft_error_coverage": easr_soft_coverage_total / max(1, easr_count),
        "local_refiner_base_loss": (
            local_refiner_base_loss_total / max(1, local_refiner_count)
        ),
        "local_refiner_final_loss": (
            local_refiner_final_loss_total / max(1, local_refiner_count)
        ),
        "local_refiner_residual_l1": (
            local_refiner_residual_l1_total / max(1, local_refiner_count)
        ),
        "local_refiner_residual_ratio": (
            local_refiner_residual_ratio_total / max(1, local_refiner_count)
        ),
        "grad_norm_before_clip": grad_norm_total / max(1, grad_norm_count),
        "grad_clip_norm": args.grad_clip_norm,
        "optimizer_step_skipped": optimizer_steps_skipped,
        "optimizer_steps": optimizer_steps,
        "epoch_seconds": epoch_seconds,
        "train_examples_per_second": examples_seen / max(epoch_seconds, 1e-8),
        "peak_cuda_memory_mb": peak_memory_mb,
    }
    if args.model == "ec_sti":
        epoch_stats["ec_sti_gain_prediction_loss"] = (
            ec_sti_gain_loss_total / max(1, count)
        )
        for key, values in ec_sti_values.items():
            tensor = torch.cat(values) if values else torch.full((1,), float("nan"))
            epoch_stats[f"ec_sti_{key}_mean"] = float(tensor.mean())
    if args.model == "ecsi":
        for key, value in ecsi_diag_totals.items():
            epoch_stats[ecsi_stat_key(key)] = value / max(1, ecsi_diag_counts[key])
        epoch_stats["ecsi_all_finite"] = ecsi_all_finite
        epoch_stats["ecsi_waveform_loss"] = (
            ecsi_waveform_loss_total / max(1, ecsi_count)
        )
        epoch_stats["ecsi_error_loss"] = (
            ecsi_error_loss_total / max(1, ecsi_count)
        )
        epoch_stats["ecsi_total_loss"] = (
            ecsi_total_loss_total / max(1, ecsi_count)
        )
        epoch_stats["ecsi_diagnostic_batches"] = ecsi_count
        epoch_stats["easy_anchor_loss"] = (
            ecsi_easy_anchor_loss_total / max(1, ecsi_anchor_count)
        )
        epoch_stats["global_anchor_loss"] = (
            ecsi_global_anchor_loss_total / max(1, ecsi_anchor_count)
        )
        epoch_stats["anchor_enabled"] = bool(ecsi_anchor_model is not None)
        epoch_stats["anchor_interval"] = args.ecsi_anchor_interval
        for key in S34_STAT_KEYS:
            epoch_stats[key] = ecsi_s34_totals[key] / max(1, ecsi_s34_count)
    if args.model == "srssn_ecsi":
        breakdown = guard_srssn_ecsi_freeze(
            model,
            args.srssn_ecsi_freeze_srssn,
            getattr(args, "srssn_ecsi_refine_tail_param_names", []),
            partial_unfreeze_enabled=getattr(
                args,
                "srssn_ecsi_partial_unfreeze_active",
                False,
            ),
            require_refine_tail_trainable=getattr(
                args,
                "srssn_ecsi_refine_tail_active",
                False,
            ),
        )
        control_summary = model.control_summary()
        epoch_stats["srssn_ecsi_insert_position"] = args.srssn_ecsi_insert_position
        epoch_stats["srssn_ecsi_control_mode"] = control_summary[
            "srssn_ecsi_control_mode"
        ]
        epoch_stats["cscc_params"] = control_summary["cscc_params"]
        epoch_stats["selfcal_params"] = control_summary["selfcal_params"]
        epoch_stats["selfcal_selected_hidden_channels"] = control_summary[
            "selfcal_selected_hidden_channels"
        ]
        epoch_stats["selfcal_param_target"] = control_summary[
            "selfcal_param_target"
        ]
        epoch_stats["selfcal_param_error_ratio"] = control_summary[
            "selfcal_param_error_ratio"
        ]
        epoch_stats["uses_cross_speaker_features"] = control_summary[
            "uses_cross_speaker_features"
        ]
        epoch_stats["srssn_frozen"] = bool(args.srssn_ecsi_freeze_srssn)
        epoch_stats["partial_unfreeze_enabled"] = bool(
            getattr(args, "srssn_ecsi_partial_unfreeze_enabled", False)
        )
        epoch_stats["unfreeze_refine_tail_epoch"] = (
            args.srssn_ecsi_unfreeze_refine_tail_epoch
        )
        epoch_stats["unfreeze_refine_tail_blocks"] = (
            args.srssn_ecsi_unfreeze_refine_tail_blocks
        )
        epoch_stats["refine_tail_lr"] = float(
            getattr(args, "srssn_ecsi_current_refine_tail_lr", 0.0)
        )
        epoch_stats["srssn_trainable_params"] = breakdown["srssn_trainable"]
        epoch_stats["ecsi_trainable_params"] = breakdown["ecsi_trainable"]
        epoch_stats["refine_tail_trainable_params"] = breakdown[
            "refine_tail_trainable_params"
        ]
        epoch_stats["forbidden_srssn_trainable_params"] = breakdown[
            "forbidden_srssn_trainable_params"
        ]
        epoch_stats["srssn_grad_param_count"] = srssn_ecsi_srssn_grad_param_count
        epoch_stats["ecsi_grad_param_count"] = srssn_ecsi_ecsi_grad_param_count
        epoch_stats["selfcal_grad_param_count"] = (
            srssn_ecsi_ecsi_grad_param_count
            if args.srssn_ecsi_control_mode == "self_calibration"
            else 0
        )
        epoch_stats["refine_tail_grad_param_count"] = (
            srssn_ecsi_refine_tail_grad_param_count
        )
        epoch_stats["forbidden_srssn_grad_param_count"] = (
            srssn_ecsi_forbidden_srssn_grad_param_count
        )
        if epoch_stats["forbidden_srssn_grad_param_count"] > 0:
            raise RuntimeError(
                "SRSSN-ECSI partial unfreeze guard failed: "
                "forbidden_srssn_grad_param_count="
                f"{epoch_stats['forbidden_srssn_grad_param_count']}"
            )
        epoch_stats["srssn_ecsi_update_ratio"] = (
            srssn_ecsi_update_ratio_total / max(1, srssn_ecsi_count)
        )
        epoch_stats["srssn_ecsi_update_scale"] = (
            srssn_ecsi_update_scale_total / max(1, srssn_ecsi_count)
        )
        epoch_stats["srssn_ecsi_all_finite"] = srssn_ecsi_all_finite
    if srssn_tailft_enabled(args):
        tailft_state = guard_srssn_tailft(
            model,
            getattr(args, "srssn_tailft_param_names", []),
            require_tailft_trainable=getattr(args, "srssn_tailft_active", False),
        )
        epoch_stats["tailft_enabled"] = True
        epoch_stats["tailft_unfreeze_epoch"] = args.srssn_tailft_unfreeze_epoch
        epoch_stats["tailft_unfreeze_blocks"] = args.srssn_tailft_unfreeze_blocks
        epoch_stats["tailft_lr"] = float(getattr(args, "srssn_tailft_current_lr", 0.0))
        epoch_stats["tailft_trainable_params"] = tailft_state[
            "tailft_trainable_params"
        ]
        epoch_stats["tailft_forbidden_srssn_trainable_params"] = tailft_state[
            "forbidden_srssn_trainable_params"
        ]
        epoch_stats["tailft_grad_param_count"] = tailft_grad_param_count
        epoch_stats["tailft_forbidden_srssn_grad_param_count"] = (
            tailft_forbidden_srssn_grad_param_count
        )
        if epoch_stats["tailft_forbidden_srssn_grad_param_count"] > 0:
            raise RuntimeError(
                "SRSSN tailFT guard failed: forbidden_srssn_grad_param_count="
                f"{epoch_stats['tailft_forbidden_srssn_grad_param_count']}"
            )
    return total / max(1, count), epoch_stats


@torch.no_grad()
def validate(
    model,
    loader,
    device,
    kind,
    sample_rate,
    max_batches=50,
    return_ec_sti_stats=False,
    return_ecsi_stats=False,
    ec_gain_beta=0.1,
):
    model.eval()
    totals = {"final": {key: 0.0 for key in METRIC_KEYS}}
    if is_two_stage_model(kind):
        totals["coarse"] = {key: 0.0 for key in METRIC_KEYS}
    if kind == "ecsi":
        totals["before_ecsi"] = {key: 0.0 for key in METRIC_KEYS}
        totals["after_update"] = {key: 0.0 for key in METRIC_KEYS}
    count = 0
    ecsi_update_total = 0.0
    ecsi_update_count = 0
    ec_values = {key: [] for key in ("a1", "a2", "p1", "p2", "t1", "t2", "u1", "u2")}
    for mixture, target in loader:
        non_blocking = device.type == "cuda" and bool(loader.pin_memory)
        mixture = mixture.to(device, non_blocking=non_blocking)
        target = target.to(device, non_blocking=non_blocking)
        if kind == "ecsi":
            output = model(
                mixture,
                return_diagnostics=True,
                return_stage_waveforms=True,
            )
            estimate = output["after_consistency"]
            for diagnostics in output["diagnostics"]:
                ecsi_update_total += float(diagnostics["update_ratio"])
                ecsi_update_count += 1
            for stage, output_key in (
                ("before_ecsi", "before_ecsi"),
                ("after_update", "after_update"),
            ):
                stage_metrics = evaluate_batch(
                    mixture,
                    output[output_key],
                    target,
                    sample_rate,
                )
                for key in totals[stage]:
                    totals[stage][key] += stage_metrics[key]
        elif kind == "ec_sti":
            use_gain_targets = model.conditioning == "state_error"
            output = model(
                mixture,
                return_ec_sti_stats=True,
                target=target if use_gain_targets else None,
                compute_gain_targets=use_gain_targets,
            )
            estimate = output["final"]
            for key, output_key in (
                ("a1", "alpha_repeat1"),
                ("a2", "alpha_repeat2"),
                ("p1", "predicted_gain_repeat1"),
                ("p2", "predicted_gain_repeat2"),
                ("u1", "state_update_ratio_repeat1"),
                ("u2", "state_update_ratio_repeat2"),
            ):
                ec_values[key].append(output[output_key].detach().float().cpu())
            if use_gain_targets:
                ec_values["t1"].append(output["gain_target_repeat1"].cpu())
                ec_values["t2"].append(output["gain_target_repeat2"].cpu())
        elif kind == "easr":
            output = model(mixture, return_coarse=True)
            estimate = output["final"]
            coarse = output["coarse"]
            coarse_metrics = evaluate_batch(mixture, coarse, target, sample_rate)
            for key in totals["coarse"]:
                totals["coarse"][key] += coarse_metrics[key]
        elif is_two_stage_model(kind):
            estimate, coarse = model(mixture, return_coarse=True)
            coarse_metrics = evaluate_batch(mixture, coarse, target, sample_rate)
            for key in totals["coarse"]:
                totals["coarse"][key] += coarse_metrics[key]
        else:
            estimate = model(mixture)
        metrics = evaluate_batch(mixture, estimate, target, sample_rate)
        for key in totals["final"]:
            totals["final"][key] += metrics[key]
        count += 1
        if max_batches > 0 and count >= max_batches:
            break
    averaged = {
        stage: {key: value / max(1, count) for key, value in values.items()}
        for stage, values in totals.items()
    }
    if return_ecsi_stats:
        return averaged, {
            "update_ratio": ecsi_update_total / max(1, ecsi_update_count),
            "effective_consistency_lambda": float(
                model.effective_consistency_lambda
            ),
        }
    if not return_ec_sti_stats:
        return averaged
    def spearman(x, y):
        if x.numel() < 2:
            return float("nan")
        rx = torch.argsort(torch.argsort(x)).float()
        ry = torch.argsort(torch.argsort(y)).float()
        rx = rx - rx.mean(); ry = ry - ry.mean()
        denominator = rx.norm() * ry.norm()
        return float((rx * ry).sum() / denominator) if denominator > 0 else float("nan")

    stats = {}
    for key, values in ec_values.items():
        tensor = torch.cat(values) if values else torch.full((1,), float("nan"))
        stats[f"ec_{key}_mean"] = float(tensor.mean())
        stats[f"ec_{key}_std"] = float(tensor.std(unbiased=False))
        stats[f"ec_{key}_min"] = float(tensor.min())
        stats[f"ec_{key}_max"] = float(tensor.max())
    for index in (1, 2):
        predictions = torch.cat(ec_values[f"p{index}"]) if ec_values[f"p{index}"] else None
        targets = torch.cat(ec_values[f"t{index}"]) if ec_values[f"t{index}"] else None
        stats[f"gain_mae_r{index}"] = (
            float((predictions - targets).abs().mean()) if targets is not None else float("nan")
        )
        stats[f"gain_spearman_r{index}"] = (
            spearman(predictions, targets) if targets is not None else float("nan")
        )
    stats["gain_prediction_loss"] = float("nan")
    if ec_values["t1"]:
        synthetic = {
            "predicted_gain_repeat1": torch.cat(ec_values["p1"]),
            "predicted_gain_repeat2": torch.cat(ec_values["p2"]),
            "gain_target_repeat1": torch.cat(ec_values["t1"]),
            "gain_target_repeat2": torch.cat(ec_values["t2"]),
        }
        stats["gain_prediction_loss"] = float(
            ec_sti_gain_prediction_loss(synthetic, beta=ec_gain_beta)
        )
    return averaged, stats


def write_history_csv(path, rows):
    fieldnames = [
        "seed",
        "model_kind",
        "model_display_name",
        "sti_profile",
        "sti_num_repeats",
        "unique_dprnn_blocks",
        "total_dprnn_executions",
        "epoch",
        "stage",
        "train_loss",
        "validation_SI-SNRi",
        "best_validation_SI-SNRi",
        "SI-SNRi_before_ecsi",
        "SI-SNRi_after_update",
        "SI-SNRi_after_consistency",
        "target_consistency_lambda",
        "effective_consistency_lambda",
        "update_ratio",
        "ecsi_update_mode",
        "hard_error_q",
        "hard_error_fraction",
        "update_gate_mean",
        "update_gate_hard_mean",
        "update_gate_easy_mean",
        "update_gate_hard_minus_easy",
        "delta_abs_mean",
        "delta_abs_hard_mean",
        "delta_abs_easy_mean",
        "delta_abs_hard_minus_easy",
        "update_budget_loss",
        "low_error_identity_loss",
        "hard_error_activation_reward",
        "hard_gate_margin_loss",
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
        "easy_anchor_loss",
        "global_anchor_loss",
        "anchor_enabled",
        "anchor_interval",
        "learning_rate",
        "ecsi_trunk_lr",
        "ecsi_lr",
        "waveform_loss",
        "ecsi_error_loss",
        "total_loss",
        "ecsi_update_scale",
        "ecsi_error_std",
        "ecsi_analytic_error_std",
        "grad_norm_before_clip",
        "grad_clip_norm",
        "optimizer_step_skipped",
        "epoch_seconds",
        "train_examples_per_second",
        "optimizer_steps",
        "peak_cuda_memory_mb",
        "gate_learning_rate",
        "ec_sti_phase",
        "ec_sti_conditioning",
        "alpha_r1_mean",
        "alpha_r1_std",
        "alpha_r1_min",
        "alpha_r1_max",
        "alpha_r2_mean",
        "alpha_r2_std",
        "alpha_r2_min",
        "alpha_r2_max",
        "predicted_gain_r1_mean",
        "predicted_gain_r1_std",
        "predicted_gain_r2_mean",
        "predicted_gain_r2_std",
        "target_gain_r1_mean",
        "target_gain_r1_std",
        "target_gain_r2_mean",
        "target_gain_r2_std",
        "gain_mae_r1",
        "gain_mae_r2",
        "gain_spearman_r1",
        "gain_spearman_r2",
        "gain_prediction_loss",
        "srssn_ecsi_insert_position",
        "srssn_ecsi_control_mode",
        "cscc_params",
        "selfcal_params",
        "selfcal_selected_hidden_channels",
        "selfcal_param_target",
        "selfcal_param_error_ratio",
        "uses_cross_speaker_features",
        "srssn_frozen",
        "partial_unfreeze_enabled",
        "unfreeze_refine_tail_epoch",
        "unfreeze_refine_tail_blocks",
        "refine_tail_lr",
        "srssn_trainable_params",
        "ecsi_trainable_params",
        "refine_tail_trainable_params",
        "forbidden_srssn_trainable_params",
        "srssn_grad_param_count",
        "ecsi_grad_param_count",
        "selfcal_grad_param_count",
        "refine_tail_grad_param_count",
        "forbidden_srssn_grad_param_count",
        "srssn_ecsi_update_ratio",
        "srssn_ecsi_update_scale",
        "srssn_ecsi_nan_or_inf",
        "tailft_enabled",
        "tailft_unfreeze_epoch",
        "tailft_unfreeze_blocks",
        "tailft_lr",
        "tailft_trainable_params",
        "tailft_forbidden_srssn_trainable_params",
        "tailft_grad_param_count",
        "tailft_forbidden_srssn_grad_param_count",
        *METRIC_KEYS,
    ]
    if rows:
        base_fieldnames = list(fieldnames)
        extra_fields = sorted(
            set().union(*(row.keys() for row in rows)) - set(base_fieldnames)
        )
        fieldnames = base_fieldnames + extra_fields

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_training_history(path, rows):
    if not rows:
        return
    epochs = sorted({int(row["epoch"]) for row in rows})
    losses = []
    for epoch in epochs:
        epoch_rows = [row for row in rows if int(row["epoch"]) == epoch]
        losses.append(float(epoch_rows[0]["train_loss"]))

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), dpi=150, sharex=True)
    axes[0].plot(epochs, losses, marker="o", label="train loss")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for stage in sorted({row["stage"] for row in rows}):
        stage_rows = [row for row in rows if row["stage"] == stage]
        x = [int(row["epoch"]) for row in stage_rows]
        axes[1].plot(x, [float(row["SI-SNRi"]) for row in stage_rows], marker="o", label=f"{stage} SI-SNRi")
        axes[1].plot(x, [float(row["SI-SDRi"]) for row in stage_rows], marker="s", label=f"{stage} SI-SDRi")
        axes[2].plot(x, [float(row["SNRi"]) for row in stage_rows], marker="o", label=f"{stage} SNRi")
        axes[2].plot(x, [float(row["SDRi"]) for row in stage_rows], marker="s", label=f"{stage} SDRi")
        axes[2].plot(x, [float(row["SSNRi"]) for row in stage_rows], marker="^", label=f"{stage} SSNRi")

    axes[1].set_ylabel("dB")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("dB")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def set_multiexit_early_adapter_trainable(model):
    separator = getattr(model, "coarse_separator", None)
    early_adapter = getattr(separator, "early_adapter", None)
    early_mask = getattr(separator, "early_mask", None)
    if early_adapter is None:
        raise RuntimeError("early_adapter mode requires --early-adapter-channels > 0")
    if early_mask is None:
        raise RuntimeError("early_adapter mode requires a multiexit early mask head")

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in (early_adapter, early_mask):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def load_baseline_into_branch_multiexit(model, checkpoint_path, map_location="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("kind") != "baseline":
        raise ValueError("branch_multiexit must initialize from a baseline checkpoint")

    source = checkpoint["state_dict"]
    target = model.state_dict()
    separator = model.coarse_separator
    shared_count = len(separator.shared_blocks)
    mapped = {}

    for key, value in source.items():
        target_key = None
        if key.startswith("encoder."):
            target_key = "coarse_encoder." + key[len("encoder.") :]
        elif key.startswith("decoder."):
            target_key = "coarse_decoder." + key[len("decoder.") :]
        elif key.startswith("separator.norm."):
            target_key = "coarse_separator.norm." + key[len("separator.norm.") :]
        elif key.startswith("separator.bottleneck."):
            target_key = (
                "coarse_separator.bottleneck."
                + key[len("separator.bottleneck.") :]
            )
        elif key.startswith("separator.prelu."):
            target_key = (
                "coarse_separator.final_prelu."
                + key[len("separator.prelu.") :]
            )
        elif key.startswith("separator.mask."):
            target_key = (
                "coarse_separator.final_mask."
                + key[len("separator.mask.") :]
            )
        elif key.startswith("separator.blocks."):
            rest = key[len("separator.blocks.") :]
            block_index_text, suffix = rest.split(".", 1)
            block_index = int(block_index_text)
            if block_index < shared_count:
                target_key = f"coarse_separator.shared_blocks.{block_index}.{suffix}"
            else:
                target_key = (
                    "coarse_separator.final_blocks."
                    f"{block_index - shared_count}.{suffix}"
                )

        if target_key is None:
            continue
        if target_key not in target:
            raise RuntimeError(f"Mapped key is not present in branch model: {target_key}")
        if tuple(value.shape) != tuple(target[target_key].shape):
            raise RuntimeError(
                f"Shape mismatch for {target_key}: "
                f"{tuple(value.shape)} vs {tuple(target[target_key].shape)}"
            )
        mapped[target_key] = value

    result = model.load_state_dict(mapped, strict=False)
    allowed_missing_prefixes = (
        "coarse_separator.early_blocks.",
        "coarse_separator.early_prelu.",
        "coarse_separator.early_mask.",
        "early_decoder.",
    )
    bad_missing = [
        key
        for key in result.missing_keys
        if not key.startswith(allowed_missing_prefixes)
    ]
    if result.unexpected_keys or bad_missing:
        raise RuntimeError(
            "Branch baseline loading failed. "
            f"unexpected={result.unexpected_keys}, bad_missing={bad_missing}"
        )
    return len(mapped)


def load_baseline_into_easr(model, checkpoint_path, map_location="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("kind") != "baseline":
        raise ValueError(f"EASR coarse init requires a baseline checkpoint, got {checkpoint.get('kind')}")
    source = checkpoint["state_dict"]
    target = model.state_dict()
    prefixes = {
        "encoder.": "coarse_encoder.",
        "separator.": "coarse_separator.",
        "decoder.": "coarse_decoder.",
    }
    mapped = {}
    shape_mismatch = []
    for key, value in source.items():
        target_key = None
        for source_prefix, target_prefix in prefixes.items():
            if key.startswith(source_prefix):
                target_key = target_prefix + key[len(source_prefix) :]
                break
        if target_key is None:
            continue
        if target_key not in target:
            continue
        if tuple(value.shape) != tuple(target[target_key].shape):
            shape_mismatch.append((target_key, tuple(value.shape), tuple(target[target_key].shape)))
            continue
        mapped[target_key] = value

    expected = [
        key
        for key in target
        if key.startswith(("coarse_encoder.", "coarse_separator.", "coarse_decoder."))
    ]
    missing = [key for key in expected if key not in mapped]
    unexpected = [
        key
        for key in mapped
        if key not in target
    ]
    if missing or unexpected or shape_mismatch or len(mapped) != len(expected):
        raise RuntimeError(
            "EASR coarse initialization failed: "
            f"missing keys={missing}, "
            f"unexpected keys={unexpected}, "
            f"shape mismatch keys={shape_mismatch}, "
            f"loaded tensor count={len(mapped)}, "
            f"expected tensor count={len(expected)}"
        )
    result = model.load_state_dict(mapped, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys while loading EASR coarse stage: {result.unexpected_keys}")
    return len(mapped), len(expected)


def set_branch_multiexit_early_trainable(model):
    separator = model.coarse_separator
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    trainable_modules = (
        separator.early_blocks,
        separator.early_prelu,
        separator.early_mask,
        model.early_decoder,
    )
    for module in trainable_modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def set_easr_coarse_trainable(model, scope: str):
    for module in (model.coarse_encoder, model.coarse_separator, model.coarse_decoder):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    if scope == "none":
        return "none"
    modules = []
    if scope == "decoder":
        modules = [model.coarse_decoder]
    elif scope == "last_block":
        modules = [model.coarse_separator.blocks[-1]]
    elif scope == "last_block_decoder":
        modules = [model.coarse_separator.blocks[-1], model.coarse_decoder]
    elif scope == "all":
        modules = [model.coarse_encoder, model.coarse_separator, model.coarse_decoder]
    else:
        raise ValueError(f"Unknown EASR coarse unfreeze scope: {scope}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return scope


def summarize_optimizer_groups(optimizer):
    for group in optimizer.param_groups:
        params = list(group["params"])
        tensor_count = len(params)
        param_count = sum(parameter.numel() for parameter in params)
        print(
            "optimizer group "
            f"name={group.get('name', 'unnamed')} "
            f"trainable_tensors={tensor_count} "
            f"trainable_params={param_count} "
            f"lr={group['lr']}"
        )


def ecsi_stat_key(key: str):
    return key if key.startswith("ecsi_") else f"ecsi_{key}"


def ecsi_consistency_lambda_for_epoch(epoch, warmup_epochs, target_lambda):
    epoch = int(epoch)
    warmup_epochs = int(warmup_epochs)
    target_lambda = float(target_lambda)
    if epoch <= 0:
        return 0.0
    if warmup_epochs <= 0:
        return target_lambda
    return target_lambda * min(epoch / warmup_epochs, 1.0)


def configure_ecsi_consistency_for_epoch(
    model,
    epoch,
    warmup_epochs,
    target_lambda,
):
    effective = ecsi_consistency_lambda_for_epoch(
        epoch,
        warmup_epochs,
        target_lambda,
    )
    model.set_consistency_lambda(effective)
    return effective


def ecsi_training_state(model):
    trunk_modules = (model.encoder, model.separator, model.decoder)
    trunk_total = sum(
        parameter.numel()
        for module in trunk_modules
        for parameter in module.parameters()
    )
    trunk_trainable = sum(
        parameter.numel()
        for module in trunk_modules
        for parameter in module.parameters()
        if parameter.requires_grad
    )
    ecsi_total = sum(parameter.numel() for parameter in model.ecsi_block.parameters())
    ecsi_trainable = sum(
        parameter.numel()
        for parameter in model.ecsi_block.parameters()
        if parameter.requires_grad
    )
    return {
        "trunk_total": trunk_total,
        "trunk_trainable": trunk_trainable,
        "ecsi_total": ecsi_total,
        "ecsi_trainable": ecsi_trainable,
    }


def set_baseline_prefix_frozen(model, prefix_blocks: int):
    if prefix_blocks <= 0:
        return {"frozen_prefix_params": 0, "trainable_params": sum(p.numel() for p in model.parameters())}
    if not hasattr(model, "encoder") or not hasattr(model, "separator"):
        raise ValueError("--baseline-freeze-prefix-blocks requires a baseline model")
    blocks = getattr(model.separator, "blocks", None)
    if blocks is None:
        raise ValueError("Baseline separator does not expose separator.blocks")
    if prefix_blocks > len(blocks):
        raise ValueError(
            f"--baseline-freeze-prefix-blocks={prefix_blocks} exceeds "
            f"available separator blocks={len(blocks)}"
        )

    modules = [model.encoder]
    for name in ("norm", "bottleneck"):
        module = getattr(model.separator, name, None)
        if module is None:
            raise ValueError(f"Baseline separator is missing separator.{name}")
        modules.append(module)
    modules.extend(blocks[index] for index in range(prefix_blocks))

    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"frozen_prefix_params": frozen, "trainable_params": trainable}


def checkpoint_config_from_args(args, cfg, model):
    config = vars(args).copy()
    config.update(cfg.to_dict())
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    config.update(
        {
            "model": args.model,
            "model_kind": args.model,
            "learning_rate": args.lr,
            "total_parameters": total_parameters,
            "seed": args.seed,
        }
    )
    if args.model == "ecsi":
        breakdown = model.parameter_breakdown()
        config.update(
            {
                "ecsi_trunk_lr": args.ecsi_trunk_lr,
                "ecsi_lr": args.ecsi_lr,
                "ecsi_error_loss_weight": args.ecsi_error_loss_weight,
                "ecsi_update_scale_min": args.ecsi_update_scale_min,
                "ecsi_update_scale_max": args.ecsi_update_scale_max,
                "ecsi_update_scale_init": args.ecsi_update_scale_init,
                "ecsi_update_mode": getattr(
                    args, "ecsi_update_mode", cfg.ecsi_update_mode
                ),
                "ecsi_hard_error_q": getattr(
                    args, "ecsi_hard_error_q", cfg.ecsi_hard_error_q
                ),
                "ecsi_hard_loss_weight": getattr(
                    args, "ecsi_hard_loss_weight", cfg.ecsi_hard_loss_weight
                ),
                "ecsi_update_budget_weight": getattr(
                    args,
                    "ecsi_update_budget_weight",
                    cfg.ecsi_update_budget_weight,
                ),
                "ecsi_low_error_identity_weight": getattr(
                    args,
                    "ecsi_low_error_identity_weight",
                    cfg.ecsi_low_error_identity_weight,
                ),
                "ecsi_calibration_hidden": getattr(
                    args,
                    "ecsi_calibration_hidden",
                    cfg.ecsi_calibration_hidden,
                ),
                "ecsi_hard_gate_margin": getattr(
                    args, "ecsi_hard_gate_margin", cfg.ecsi_hard_gate_margin
                ),
                "dprnn_trunk_parameters": breakdown["trunk"],
                "ecsi_parameters": breakdown["ecsi"],
                "unique_dprnn_blocks": args.num_blocks,
                "total_dprnn_executions": args.num_blocks
                + cfg.ecsi_num_repeats
                + 1,
            }
        )
    return config


def strict_load_resume_weights(model, cfg, checkpoint, expected_kind):
    checkpoint_kind = checkpoint.get("kind")
    if checkpoint_kind != expected_kind:
        raise ValueError(
            "Resume model kind mismatch: "
            f"checkpoint={checkpoint_kind!r}, requested={expected_kind!r}"
        )

    config_values = checkpoint.get("config", {})
    fields = cfg.__class__.__dataclass_fields__
    checkpoint_model_config = cfg.__class__(
        **{key: value for key, value in config_values.items() if key in fields}
    )
    incompatible = []
    current_config = cfg.to_dict()
    for key, checkpoint_value in checkpoint_model_config.to_dict().items():
        current_value = current_config[key]
        if checkpoint_value != current_value:
            incompatible.append(
                f"{key}: checkpoint={checkpoint_value!r}, current={current_value!r}"
            )

    source = checkpoint.get("state_dict")
    if source is None:
        raise ValueError("Resume checkpoint has no state_dict")
    target = model.state_dict()
    missing = sorted(set(target) - set(source))
    unexpected = sorted(set(source) - set(target))
    shape_mismatch = sorted(
        f"{key}: checkpoint={tuple(source[key].shape)}, current={tuple(target[key].shape)}"
        for key in set(target) & set(source)
        if target[key].shape != source[key].shape
    )
    if incompatible or missing or unexpected or shape_mismatch:
        details = ["Resume checkpoint is incompatible with the requested model."]
        if incompatible:
            details.append("config mismatch: " + "; ".join(incompatible))
        if missing:
            details.append("missing keys: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected keys: " + ", ".join(unexpected))
        if shape_mismatch:
            details.append("shape mismatch: " + "; ".join(shape_mismatch))
        raise RuntimeError("\n".join(details))
    model.load_state_dict(source, strict=True)


def restore_full_training_state(checkpoint, optimizer, scaler, scheduler=None):
    required = ("optimizer_state_dict", "scaler_state_dict", "epoch")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(
            "Full resume requires a new-format training checkpoint; missing "
            + ", ".join(missing)
        )
    try:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    except (ValueError, RuntimeError) as error:
        raise RuntimeError(f"Optimizer state is incompatible: {error}") from error
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if scheduler is not None:
        if "scheduler_state_dict" not in checkpoint:
            raise ValueError("Full resume requires scheduler_state_dict")
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return {
        "start_epoch": int(checkpoint["epoch"]) + 1,
        "global_step": int(checkpoint.get("global_step", 0)),
        "best_metric": float(checkpoint.get("best_metric", -1e9)),
        "history_rows": list(checkpoint.get("history_rows", [])),
    }


def model_parameters_are_finite(model):
    return all(
        torch.isfinite(parameter.detach()).all().item()
        for parameter in model.parameters()
    )


def save_ecsi_training_checkpoints(
    output_dir,
    model,
    cfg,
    args,
    optimizer,
    scaler,
    scheduler,
    epoch,
    global_step,
    best_metric,
    history_rows,
    improved,
):
    if not model_parameters_are_finite(model):
        raise RuntimeError(
            "Refusing to save ECSI checkpoint because model parameters are non-finite"
        )
    output_dir = Path(output_dir)
    common = {
        "model": model,
        "config": cfg,
        "kind": "ecsi",
        "epoch": epoch,
        "best_metric": best_metric,
        "extra_config": checkpoint_config_from_args(args, cfg, model),
        "optimizer": optimizer,
        "scaler": scaler,
        "scheduler": scheduler,
        "global_step": global_step,
        "history_rows": history_rows,
    }
    last = output_dir / "ecsi_dprnn_last.pt"
    save_checkpoint(last, **common)
    saved = {"last": last}
    if improved:
        best = output_dir / "ecsi_dprnn_best.pt"
        legacy = output_dir / "ecsi_dprnn_librimix.pt"
        save_checkpoint(best, **common)
        save_checkpoint(legacy, **common)
        saved.update({"best": best, "legacy": legacy})
    return saved


def main():
    args = parse_args()
    if args.grad_clip_norm < 0:
        raise ValueError("--grad-clip-norm must be >= 0")
    initialization_options = [
        args.init_checkpoint,
        args.init_sti_checkpoint,
        args.ecsi_init_from_b4,
        args.ecsi_init_from_baseline,
        args.init_baseline_checkpoint,
    ]
    if args.resume_checkpoint and any(initialization_options):
        raise ValueError(
            "--resume-checkpoint cannot be combined with initialization checkpoints"
        )
    local_compatibility_messages = normalize_local_refiner_legacy_args(args)
    validate_teacher_gap_args(args)
    validate_distill_args(args)
    validate_trajectory_args(args)
    validate_baseline_repeat_args(args)
    validate_sti_args(args)
    validate_local_refiner_args(args)
    validate_ec_sti_args(args)
    validate_ecsi_args(args)
    validate_srssn_ecsi_args(args)
    validate_srssn_tailft_args(args)
    set_seed(args.seed)
    print(f"seed={args.seed}")
    for message in local_compatibility_messages:
        print(message)
    device = resolve_device(args.device)
    if args.accum_steps < 1:
        raise ValueError("--accum-steps must be >= 1")
    amp_enabled = args.amp and device.type == "cuda"
    if args.amp and not amp_enabled:
        print("AMP requested, but CUDA is not available; continuing without AMP.")
    if args.pin_memory is None:
        args.pin_memory = device.type == "cuda"
    if args.persistent_workers is None:
        args.persistent_workers = device.type == "cuda" and args.num_workers > 0
    if args.num_workers == 0:
        args.persistent_workers = False
    print(
        "DataLoader: "
        f"num_workers={args.num_workers} prefetch_factor={args.prefetch_factor} "
        f"persistent_workers={args.persistent_workers} pin_memory={args.pin_memory}"
    )
    cfg = model_config_from_args(args)
    model = build_model(args.model, cfg).to(device)
    resume_payload = None
    if args.model in {"sti", "ec_sti"}:
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        print(f"model_kind={args.model}")
        print(
            f"model_display_name={'EC-STI' if args.model == 'ec_sti' else sti_display_name(cfg)}"
        )
        print(f"sti_profile={cfg.sti_profile}")
        print(f"sti_num_repeats={cfg.sti_num_repeats}")
        print(f"unique_dprnn_blocks={cfg.unique_dprnn_blocks}")
        print(f"total_dprnn_executions={cfg.total_dprnn_executions}")
        print(f"parameter_count={parameter_count}")
    if args.model == "baseline":
        print(f"baseline_repeat_last_block={cfg.baseline_repeat_last_block}")
        if cfg.baseline_repeat_last_block > 0:
            print(f"baseline tied-tail mode: repeat_last_block={cfg.baseline_repeat_last_block}")
    teacher_model = load_teacher_model(args, device)
    if args.resume_checkpoint:
        resume_payload = torch.load(args.resume_checkpoint, map_location=device)
        strict_load_resume_weights(model, cfg, resume_payload, args.model)
        if args.resume_mode == "weights_only":
            print(
                "weights-only initialization (strict=True) from "
                f"{args.resume_checkpoint}; optimizer/scaler/epoch were not restored"
            )
        else:
            print(
                f"loaded strict full-resume model weights from {args.resume_checkpoint}"
            )
    elif args.init_checkpoint:
        checkpoint_model, _, checkpoint_kind = load_checkpoint(
            args.init_checkpoint,
            map_location=device,
        )
        if args.model == "srssn_ecsi" and checkpoint_kind == "srssn":
            report = load_srssn_into_srssn_ecsi(
                model,
                args.init_checkpoint,
                map_location=device,
            )
            print(
                "initialized SRSSN-ECSI from frozen V2/SRSSN checkpoint "
                f"{args.init_checkpoint}"
            )
            print(f"loaded_srssn_tensor_count={report['loaded_tensor_count']}")
            print(
                "new_ecsi_tensor_count="
                f"{report['missing_ecsi_tensor_count']}"
            )
        elif checkpoint_kind != args.model:
            raise ValueError(
                f"--init-checkpoint kind mismatch: checkpoint={checkpoint_kind}, "
                f"requested={args.model}"
            )
        else:
            model.load_state_dict(checkpoint_model.state_dict(), strict=True)
            print(f"loaded exact student initialization from {args.init_checkpoint}")
            print("student initialization strict=True")
    elif args.init_sti_checkpoint:
        report = load_sti_into_ec_sti(
            model,
            args.init_sti_checkpoint,
            map_location=device,
        )
        print(f"loaded STI-2 initialization from {args.init_sti_checkpoint}")
        print("strict_except_gate=True")
        print(f"missing_gate_keys={report['missing_gate_keys']}")
        print(f"unexpected_keys={report['unexpected_keys']}")
        print(f"shape_mismatch={report['shape_mismatch']}")
        print(f"source_unique_blocks={report['source_unique_blocks']}")
        print(f"source_repeats={report['source_repeats']}")
        print(f"source_total_executions={report['source_total_executions']}")
        print(f"ec_sti_conditioning={cfg.ec_sti_conditioning}")
        print("alpha_initialized_at=1.0")
        print("gain_initialized_at_db=0.0")
    elif args.ecsi_init_from_baseline:
        report = load_baseline_into_ecsi(
            model,
            args.ecsi_init_from_baseline,
            map_location=device,
        )
        print(
            "loaded strict B3 baseline initialization from "
            f"{args.ecsi_init_from_baseline}"
        )
        for key in (
            "loaded_tensor_count",
            "missing_keys",
            "unexpected_keys",
            "shape_mismatches",
            "loaded_encoder_count",
            "loaded_separator_count",
            "loaded_projection_count",
            "loaded_decoder_count",
        ):
            print(f"{key}={report[key]}")
        report_path = Path(args.output_dir) / "ecsi_initialization_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    elif args.ecsi_init_from_b4:
        report = load_b4_into_ecsi(model, args.ecsi_init_from_b4, map_location=device)
        print(f"loaded ECSI partial initialization from {args.ecsi_init_from_b4}")
        print(f"loaded_keys={report['loaded_keys']} prefixes={report['loaded_prefixes']}")
        print(f"intentionally_skipped={len(report['intentionally_skipped_keys'])}")
        print(f"new_ecsi_parameters={report['new_ecsi_parameters']}")
        report_path = Path(args.output_dir) / "ecsi_initialization_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    elif args.init_baseline_checkpoint:
        if args.model == "baseline":
            raise ValueError("--init-baseline-checkpoint is only valid for two-stage models")
        if args.model == "local_sparse_refiner":
            loaded = load_baseline_into_local_refiner(
                model,
                args.init_baseline_checkpoint,
                map_location=device,
            )
            print(
                f"strictly loaded {loaded} B4 tensors into S31 base "
                "(complete key and shape match)"
            )
        elif args.model == "branch_multiexit":
            loaded = load_baseline_into_branch_multiexit(
                model,
                args.init_baseline_checkpoint,
                map_location=device,
            )
        elif args.model == "easr":
            loaded, expected = load_baseline_into_easr(
                model,
                args.init_baseline_checkpoint,
                map_location=device,
            )
            print(
                "loaded EASR coarse stage from V0 baseline "
                f"({loaded}/{expected} tensors, strict shape check)"
            )
        else:
            loaded = load_baseline_into_coarse(
                model,
                args.init_baseline_checkpoint,
                map_location=device,
            )
            print(f"loaded {loaded} V0 baseline tensors into {args.model} coarse stage")
    if args.model == "local_sparse_refiner":
        if args.freeze_base:
            model.set_base_trainable(False)
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("S31 local sparse residual refiner:")
        print(f"freeze_base={args.freeze_base}")
        print(f"unfreeze_base_epoch={args.unfreeze_base_epoch}")
        print(f"refiner_parameters={model.refiner_parameter_count()}")
        print(f"residual_scale={float(model.refiner.residual_scale.detach()):.8f}")
        print(f"frozen_base_params={frozen} trainable_params={trainable}")
    if args.model == "ecsi":
        breakdown = model.parameter_breakdown()
        print(f"total_parameters={breakdown['total']}")
        print(f"dprnn_trunk_parameters={breakdown['trunk']}")
        print(f"ecsi_parameters={breakdown['ecsi']}")
        print(f"ecsi_total_parameters={breakdown['ecsi_total']}")
        print(f"ecsi_num_repeats={args.ecsi_num_repeats}")
        print("ecsi_parameters_shared=True")
        print(
            "ecsi_update_scale_bounds="
            f"[{args.ecsi_update_scale_min}, {args.ecsi_update_scale_max}] "
            f"init={args.ecsi_update_scale_init}"
        )
        print(
            f"ecsi_error_loss_weight={args.ecsi_error_loss_weight} "
            f"ecsi_trunk_lr={args.ecsi_trunk_lr} ecsi_lr={args.ecsi_lr}"
        )
        print(f"ecsi_error_mode={args.ecsi_error_mode}")
        print(f"ecsi_update_mode={args.ecsi_update_mode}")
        print(
            "ecsi_residual_calibration="
            f"hard_error_q={args.ecsi_hard_error_q} "
            f"hard_loss_weight={args.ecsi_hard_loss_weight} "
            f"update_budget_weight={args.ecsi_update_budget_weight} "
            f"low_error_identity_weight={args.ecsi_low_error_identity_weight} "
            f"calibration_hidden={args.ecsi_calibration_hidden} "
            f"hard_gate_margin={args.ecsi_hard_gate_margin}"
        )
        print(
            "ecsi_error_loss_disabled="
            f"{args.ecsi_error_mode == 'analytic_only'}"
        )
        print(f"ecsi_bypass={args.ecsi_bypass}")
        print(f"ecsi_freeze_trunk_epochs={args.ecsi_freeze_trunk_epochs}")
        print(
            "ecsi_consistency_schedule="
            f"warmup_epochs={args.ecsi_consistency_warmup_epochs} "
            f"target={args.ecsi_final_consistency_lambda}"
        )
        print(
            "ecsi_s34_mechanism="
            f"chunk_frames={args.ecsi_difficulty_chunk_frames} "
            f"hard_ratio={args.ecsi_hard_ratio} "
            f"easy_ratio={args.ecsi_easy_ratio} "
            f"hard_gain_weight={args.ecsi_hard_gain_loss_weight} "
            f"easy_identity_weight={args.ecsi_easy_identity_loss_weight} "
            f"gate_margin_weight={args.ecsi_gate_margin_loss_weight} "
            f"comp_margin_weight={args.ecsi_comp_margin_loss_weight} "
            "update_contrast_weight="
            f"{args.ecsi_update_contrast_loss_weight} "
            "update_contrast_target_ratio="
            f"{args.ecsi_update_contrast_target_ratio} "
            "easy_update_cap_weight="
            f"{args.ecsi_easy_update_cap_loss_weight} "
            f"easy_update_cap_ratio={args.ecsi_easy_update_cap_ratio} "
            f"comp_interval={args.ecsi_comp_aux_interval}"
        )
    if args.model == "multiexit" and not args.init_checkpoint:
        model.initialize_early_head_from_final()
        print("initialized multiexit early mask head from final mask head")
    elif args.model == "branch_multiexit" and not args.init_checkpoint:
        model.initialize_early_branch_from_final()
        print("initialized branch early blocks/head/decoder from frozen final path")
    if args.model == "multiexit" and args.multiexit_train_mode == "early_adapter":
        trainable = set_multiexit_early_adapter_trainable(model)
        print(
            "multiexit early-adapter mode: "
            f"frozen B6 trunk/final/decoder; trainable_params={trainable}"
        )
    if args.model == "branch_multiexit":
        if args.multiexit_train_mode != "branch_early":
            raise ValueError(
                "branch_multiexit requires --multiexit-train-mode branch_early"
            )
        trainable = set_branch_multiexit_early_trainable(model)
        print(
            "branch multiexit mode: frozen B6 shared/final path; "
            f"trainable_early_params={trainable}"
        )
    if args.baseline_freeze_prefix_blocks > 0:
        if args.model != "baseline":
            raise ValueError("--baseline-freeze-prefix-blocks is only valid for --model baseline")
        counts = set_baseline_prefix_frozen(
            model,
            args.baseline_freeze_prefix_blocks,
        )
        print("baseline prefix-frozen mode:")
        print(f"frozen_prefix_blocks={args.baseline_freeze_prefix_blocks}")
        print(f"frozen_prefix_params={counts['frozen_prefix_params']}")
        print(f"trainable_params={counts['trainable_params']}")
    if args.model == "srssn_ecsi":
        partial_unfreeze_enabled = srssn_ecsi_partial_unfreeze_enabled(args)
        refine_tail_param_names = (
            srssn_ecsi_refine_tail_param_names(
                model,
                args.srssn_ecsi_unfreeze_refine_tail_blocks,
            )
            if partial_unfreeze_enabled
            else []
        )
        args.srssn_ecsi_partial_unfreeze_enabled = partial_unfreeze_enabled
        args.srssn_ecsi_partial_unfreeze_active = partial_unfreeze_enabled
        args.srssn_ecsi_refine_tail_active = False
        args.srssn_ecsi_current_refine_tail_lr = 0.0
        args.srssn_ecsi_refine_tail_param_names = refine_tail_param_names
        if args.srssn_ecsi_freeze_srssn:
            set_srssn_ecsi_trainable_state(model, [])
        else:
            model.set_srssn_trainable(True)
        breakdown = guard_srssn_ecsi_freeze(
            model,
            args.srssn_ecsi_freeze_srssn,
            refine_tail_param_names,
            partial_unfreeze_enabled=partial_unfreeze_enabled,
        )
        control_summary = model.control_summary()
        print("SRSSN-ECSI:")
        print(f"srssn_ecsi_insert_position={args.srssn_ecsi_insert_position}")
        print(
            "srssn_ecsi_control_mode="
            f"{control_summary['srssn_ecsi_control_mode']}"
        )
        print(f"cscc_params={control_summary['cscc_params']}")
        print(f"selfcal_params={control_summary['selfcal_params']}")
        print(
            "selfcal_selected_hidden_channels="
            f"{control_summary['selfcal_selected_hidden_channels']}"
        )
        print(
            "selfcal_param_target="
            f"{control_summary['selfcal_param_target']}"
        )
        print(
            "selfcal_param_error_ratio="
            f"{control_summary['selfcal_param_error_ratio']:.6f}"
        )
        print(
            "uses_cross_speaker_features="
            f"{control_summary['uses_cross_speaker_features']}"
        )
        print(f"srssn_frozen={args.srssn_ecsi_freeze_srssn}")
        print(f"partial_unfreeze_enabled={partial_unfreeze_enabled}")
        print(
            "unfreeze_refine_tail_epoch="
            f"{args.srssn_ecsi_unfreeze_refine_tail_epoch}"
        )
        print(
            "unfreeze_refine_tail_blocks="
            f"{args.srssn_ecsi_unfreeze_refine_tail_blocks}"
        )
        print(f"refine_tail_lr={args.srssn_ecsi_refine_tail_lr}")
        print(f"srssn_params={breakdown['srssn']}")
        print(f"srssn_trainable_params={breakdown['srssn_trainable']}")
        print(f"refine_tail_param_count={breakdown['refine_tail_params']}")
        print(f"ecsi_params={breakdown['ecsi']}")
        print(f"ecsi_trainable_params={breakdown['ecsi_trainable']}")
        print(f"selfcal_trainable_params={breakdown['selfcal_trainable']}")
        print(f"total_parameters={breakdown['total']}")
        if partial_unfreeze_enabled:
            print("S39-C partial refine-tail unfreeze enabled")
            print("refine_tail_param_names=" + ",".join(refine_tail_param_names[:10]))
    if srssn_tailft_enabled(args):
        tailft_param_names = srssn_tailft_param_names(
            model,
            args.srssn_tailft_unfreeze_blocks,
        )
        args.srssn_tailft_param_names = tailft_param_names
        args.srssn_tailft_active = False
        args.srssn_tailft_current_lr = 0.0
        set_srssn_tailft_trainable_state(model, [])
        tailft_state = guard_srssn_tailft(model, tailft_param_names)
        print("V2-tailFT-only:")
        print("tailft_enabled=True")
        print(f"tailft_unfreeze_epoch={args.srssn_tailft_unfreeze_epoch}")
        print(f"tailft_unfreeze_blocks={args.srssn_tailft_unfreeze_blocks}")
        print(f"tailft_lr={args.srssn_tailft_lr}")
        print(f"tailft_param_count={tailft_state['tailft_params']}")
        print(f"tailft_trainable_params={tailft_state['tailft_trainable_params']}")
        print(
            "forbidden_srssn_trainable_params="
            f"{tailft_state['forbidden_srssn_trainable_params']}"
        )
        print("tailft_param_names=" + ",".join(tailft_param_names[:10]))
    easr_coarse_scope = None
    if args.model == "easr":
        if cfg.backbone != "dprnn":
            raise ValueError("EASR is currently intended for --backbone dprnn")
        if args.easr_gate_label != "waveform_l1_topk":
            raise ValueError("EASR v1 only supports --easr-gate-label waveform_l1_topk")
        initial_scope = (
            "none"
            if args.easr_freeze_coarse_epochs >= 1
            else args.easr_coarse_unfreeze_scope
        )
        easr_coarse_scope = set_easr_coarse_trainable(model, initial_scope)
        frozen = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        print(
            "EASR coarse training state: "
            f"epoch_scope={easr_coarse_scope} "
            f"freeze_epochs={args.easr_freeze_coarse_epochs} "
            f"frozen_params={frozen} trainable_params={trainable}"
        )
    distill_teacher_model, distill_anchor_model = load_distillation_models(args, device)
    (
        traj_teacher_model,
        student_traj_hook,
        teacher_traj_hook,
        trajectory_config,
    ) = load_trajectory_teacher_and_hooks(args, model, cfg, device)
    ecsi_anchor_model = load_ecsi_anchor_model(args, device)
    train_loader = make_loader(args, args.train_subset, True)
    valid_loader = make_loader(args, args.valid_subset, False)
    base_learning_rate = (
        args.base_learning_rate
        if args.base_learning_rate is not None
        else args.coarse_lr
    )
    ec_sti_phase = ""
    if args.model == "ec_sti":
        ec_sti_phase = (
            "gate_only"
            if args.ec_sti_conditioning != "fixed" and args.ec_sti_gate_only_epochs > 0
            else "joint"
        )
        model.set_training_phase(ec_sti_phase)
        optimizer, optim_info = make_ec_sti_optimizer(
            model,
            lr=args.lr,
            gate_lr=args.ec_sti_gate_lr,
            weight_decay=1e-5,
        )
        frozen_non_gate = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if not name.startswith("ec_sti_gate.") and not parameter.requires_grad
        )
        trainable_non_gate = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if not name.startswith("ec_sti_gate.") and parameter.requires_grad
        )
        print(f"ec_sti_phase={ec_sti_phase}")
        print(f"ec_sti_conditioning={args.ec_sti_conditioning}")
        print(f"frozen_non_gate_params={frozen_non_gate}")
        print(f"trainable_backbone_params={trainable_non_gate}")
        breakdown = model.parameter_breakdown(trainable_only=True)
        print(f"trainable_condition_params={breakdown['condition']}")
        print(f"trainable_alpha_params={breakdown['alpha']}")
        print(f"trainable_gain_params={breakdown['gain'] if args.ec_sti_conditioning == 'state_error' else 0}")
        print(f"backbone_lr={args.lr} gate_lr={args.ec_sti_gate_lr}")
        print(
            "optimizer groups: "
            f"backbone_params={optim_info['non_gate']} lr={optim_info['lr']} "
            f"gate_params={optim_info['gate']} gate_lr={optim_info['gate_lr']}"
        )
    elif args.model == "ecsi":
        optimizer, optim_info = make_ecsi_optimizer(
            model,
            trunk_lr=args.ecsi_trunk_lr,
            ecsi_lr=args.ecsi_lr,
            weight_decay=1e-5,
        )
        print(
            "optimizer groups: "
            f"trunk_params={optim_info['trunk']} "
            f"trunk_lr={optim_info['trunk_lr']} "
            f"ecsi_params={optim_info['ecsi']} "
            f"ecsi_lr={optim_info['ecsi_lr']}"
        )
    elif args.model == "srssn_ecsi":
        optimizer, optim_info = make_srssn_ecsi_optimizer(
            model,
            lr=args.lr,
            ecsi_lr=args.srssn_ecsi_lr,
            refine_tail_param_names=getattr(
                args,
                "srssn_ecsi_refine_tail_param_names",
                [],
            ),
            refine_tail_lr=0.0,
            refine_tail_weight_decay=args.srssn_ecsi_refine_tail_weight_decay,
            weight_decay=1e-5,
        )
        print(
            "optimizer groups: "
            f"srssn_params={optim_info['srssn_params']} "
            f"srssn_trainable={optim_info['srssn_trainable']} "
            f"refine_tail_params={optim_info['refine_tail_params']} "
            f"refine_tail_trainable={optim_info['refine_tail_trainable']} "
            f"refine_tail_lr={optim_info['refine_tail_lr']} "
            f"ecsi_params={optim_info['ecsi_params']} "
            f"ecsi_trainable={optim_info['ecsi_trainable']} "
            f"lr={optim_info['lr']} "
            f"ecsi_lr={optim_info['ecsi_lr']}"
        )
    elif srssn_tailft_enabled(args):
        optimizer, optim_info = make_srssn_tailft_optimizer(
            model,
            tail_param_names=getattr(args, "srssn_tailft_param_names", []),
            tail_lr=0.0,
            tail_weight_decay=args.srssn_tailft_weight_decay,
        )
        print(
            "optimizer groups: "
            f"tailft_params={optim_info['tailft_params']} "
            f"tailft_trainable={optim_info['tailft_trainable']} "
            f"tailft_lr={optim_info['tailft_lr']}"
        )
    else:
        optimizer, optim_info = make_optimizer(
            model,
            lr=args.lr,
            coarse_lr=base_learning_rate,
            weight_decay=1e-5,
        )
        print(
            "optimizer groups: "
            f"coarse_params={optim_info['coarse']} coarse_lr={optim_info['coarse_lr']} "
            f"refine_params={optim_info['refine']} lr={optim_info['lr']}"
        )
    if args.model == "easr":
        summarize_optimizer_groups(optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    scheduler = None
    best = -1e9
    start_epoch = 1
    global_step = 0
    history_rows = []
    if resume_payload is not None and args.resume_mode == "full":
        resume_state = restore_full_training_state(
            resume_payload,
            optimizer,
            scaler,
            scheduler,
        )
        start_epoch = resume_state["start_epoch"]
        global_step = resume_state["global_step"]
        best = resume_state["best_metric"]
        history_rows = resume_state["history_rows"]
        print(
            f"full resume restored: completed_epoch={start_epoch - 1} "
            f"global_step={global_step} best_metric={best:.6f}; "
            f"target_total_epochs={args.epochs}"
        )
    out = Path(args.output_dir) / f"{args.model}_{args.backbone}_librimix.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    history_csv = Path(args.output_dir) / f"{args.model}_{args.backbone}_history.csv"
    history_png = Path(args.output_dir) / f"{args.model}_{args.backbone}_training_curves.png"
    if args.validate_before_training and start_epoch == 1:
        model.set_consistency_lambda(0.0)
        epoch_zero_metrics, epoch_zero_stats = validate(
            model,
            valid_loader,
            device,
            "ecsi",
            args.sample_rate,
            max_batches=args.valid_batches,
            return_ecsi_stats=True,
        )
        best = epoch_zero_metrics["final"]["SI-SNRi"]
        epoch_zero_row = {
            "seed": args.seed,
            "model_kind": "ecsi",
            "model_display_name": "ecsi",
            "epoch": 0,
            "stage": "final",
            "train_loss": float("nan"),
            "validation_SI-SNRi": epoch_zero_metrics["final"]["SI-SNRi"],
            "best_validation_SI-SNRi": best,
            "SI-SNRi_before_ecsi": epoch_zero_metrics["before_ecsi"]["SI-SNRi"],
            "SI-SNRi_after_update": epoch_zero_metrics["after_update"]["SI-SNRi"],
            "SI-SNRi_after_consistency": epoch_zero_metrics["final"]["SI-SNRi"],
            "target_consistency_lambda": args.ecsi_final_consistency_lambda,
            "effective_consistency_lambda": epoch_zero_stats[
                "effective_consistency_lambda"
            ],
            "update_ratio": epoch_zero_stats["update_ratio"],
            "learning_rate": args.lr,
            "ecsi_trunk_lr": args.ecsi_trunk_lr,
            "ecsi_lr": args.ecsi_lr,
        }
        epoch_zero_row.update(epoch_zero_metrics["final"])
        history_rows.append(epoch_zero_row)
        write_history_csv(history_csv, history_rows)
        plot_training_history(history_png, history_rows)
        saved = save_ecsi_training_checkpoints(
            args.output_dir,
            model,
            cfg,
            args,
            optimizer,
            scaler,
            scheduler,
            epoch=0,
            global_step=0,
            best_metric=best,
            history_rows=history_rows,
            improved=True,
        )
        print(
            "epoch=0 ECSI validation: "
            f"before={epoch_zero_metrics['before_ecsi']['SI-SNRi']:.4f} "
            f"after_update={epoch_zero_metrics['after_update']['SI-SNRi']:.4f} "
            f"after_consistency={epoch_zero_metrics['final']['SI-SNRi']:.4f} "
            f"update_ratio={epoch_zero_stats['update_ratio']:.8f} "
            "target_consistency_lambda="
            f"{args.ecsi_final_consistency_lambda:.6f} "
            "effective_consistency_lambda=0.000000"
        )
        print(f"saved epoch-0 baseline-preserving checkpoint {saved['best']}")
    elif args.validate_before_training:
        print("validate-before-training skipped because full resume starts after epoch 0")
    coarse_stage_state = None
    local_base_unfrozen = not args.freeze_base
    for epoch in range(start_epoch, args.epochs + 1):
        if args.model == "ecsi":
            trunk_frozen = epoch <= args.ecsi_freeze_trunk_epochs
            model.set_trunk_trainable(not trunk_frozen)
            training_lambda = configure_ecsi_consistency_for_epoch(
                model,
                epoch,
                args.ecsi_consistency_warmup_epochs,
                args.ecsi_final_consistency_lambda,
            )
            state = ecsi_training_state(model)
            print(
                f"ECSI epoch={epoch} trunk_frozen={trunk_frozen} "
                "target_consistency_lambda="
                f"{args.ecsi_final_consistency_lambda:.6f} "
                f"effective_consistency_lambda={training_lambda:.6f}"
            )
            print(
                "ECSI parameter groups: "
                f"trunk_trainable={state['trunk_trainable']}/"
                f"{state['trunk_total']} "
                f"ecsi_trainable={state['ecsi_trainable']}/"
                f"{state['ecsi_total']}"
            )
        if args.model == "ec_sti":
            desired_phase = (
                "gate_only"
                if args.ec_sti_conditioning != "fixed" and epoch <= args.ec_sti_gate_only_epochs
                else "joint"
            )
            if desired_phase != ec_sti_phase:
                ec_sti_phase = desired_phase
                model.set_training_phase(ec_sti_phase)
                non_gate_count = sum(
                    parameter.numel()
                    for name, parameter in model.named_parameters()
                    if not name.startswith("ec_sti_gate.") and parameter.requires_grad
                )
                gate_count = sum(
                    parameter.numel()
                    for name, parameter in model.named_parameters()
                    if name.startswith("ec_sti_gate.") and parameter.requires_grad
                )
                print(f"ec_sti_phase={ec_sti_phase}")
                print(f"trainable_backbone_params={non_gate_count}")
                breakdown = model.parameter_breakdown(trainable_only=True)
                print(f"trainable_condition_params={breakdown['condition']}")
                print(f"trainable_alpha_params={breakdown['alpha']}")
                print(f"trainable_gain_params={breakdown['gain'] if args.ec_sti_conditioning == 'state_error' else 0}")
                print(f"backbone_lr={args.lr} gate_lr={args.ec_sti_gate_lr}")
        if (
            args.model == "local_sparse_refiner"
            and args.freeze_base
            and args.unfreeze_base_epoch > 0
            and epoch >= args.unfreeze_base_epoch
            and not local_base_unfrozen
        ):
            if args.local_base_unfreeze_scope == "all":
                model.set_base_trainable(True)
            else:
                set_coarse_trainable(
                    model,
                    True,
                    scope=args.local_base_unfreeze_scope,
                )
            local_base_unfrozen = True
            optimizer, optim_info = make_optimizer(
                model,
                lr=args.lr,
                coarse_lr=base_learning_rate,
                weight_decay=1e-5,
            )
            print(
                f"S31 base unfrozen at epoch={epoch}; "
                f"scope={args.local_base_unfreeze_scope} "
                f"base_lr={optim_info['coarse_lr']}"
            )
        if args.model == "easr":
            desired_scope = (
                "none"
                if epoch <= args.easr_freeze_coarse_epochs
                else args.easr_coarse_unfreeze_scope
            )
            if desired_scope != easr_coarse_scope:
                easr_coarse_scope = set_easr_coarse_trainable(model, desired_scope)
                optimizer, optim_info = make_optimizer(
                    model,
                    lr=args.lr,
                    coarse_lr=args.coarse_lr,
                    weight_decay=1e-5,
                )
                print(
                    "EASR coarse training state changed: "
                    f"epoch={epoch} epoch_scope={easr_coarse_scope}"
                )
                print(
                    "optimizer groups: "
                    f"coarse_params={optim_info['coarse']} coarse_lr={optim_info['coarse_lr']} "
                    f"refine_params={optim_info['refine']} lr={optim_info['lr']}"
                )
                summarize_optimizer_groups(optimizer)
        skip_coarse_stage_schedule = (
            args.model == "srssn_ecsi" and args.srssn_ecsi_freeze_srssn
        ) or srssn_tailft_enabled(args)
        if (
            is_two_stage_model(args.model)
            and not skip_coarse_stage_schedule
            and args.model not in {
                "multiexit",
                "branch_multiexit",
                "easr",
                "local_sparse_refiner",
            }
        ):
            if epoch <= args.freeze_coarse_epochs:
                new_state = "all_frozen"
            else:
                new_state = f"{args.coarse_unfreeze_scope}_unfrozen"

            if new_state != coarse_stage_state:
                set_coarse_trainable(model, False, scope="all")
                if epoch <= args.freeze_coarse_epochs:
                    print("coarse stage all frozen")
                else:
                    changed = set_coarse_trainable(
                        model,
                        True,
                        scope=args.coarse_unfreeze_scope,
                    )
                    print(
                        f"coarse stage {args.coarse_unfreeze_scope} unfrozen "
                        f"({changed} tensors)"
                    )
                coarse_stage_state = new_state
        if args.model == "srssn_ecsi" and args.srssn_ecsi_freeze_srssn:
            partial_state = configure_srssn_ecsi_partial_unfreeze_for_epoch(
                model,
                optimizer,
                args,
                epoch,
            )
            args.srssn_ecsi_refine_tail_active = partial_state["refine_tail_active"]
            args.srssn_ecsi_current_refine_tail_lr = partial_state["refine_tail_lr"]
            guard_srssn_ecsi_freeze(
                model,
                True,
                getattr(args, "srssn_ecsi_refine_tail_param_names", []),
                partial_unfreeze_enabled=partial_state["partial_unfreeze_enabled"],
                require_refine_tail_trainable=partial_state["refine_tail_active"],
            )
        if srssn_tailft_enabled(args):
            tailft_state = configure_srssn_tailft_for_epoch(
                model,
                optimizer,
                args,
                epoch,
            )
            args.srssn_tailft_active = tailft_state["tailft_active"]
            args.srssn_tailft_current_lr = tailft_state["tailft_lr"]
            guard_srssn_tailft(
                model,
                getattr(args, "srssn_tailft_param_names", []),
                require_tailft_trainable=tailft_state["tailft_active"],
            )
        loss, epoch_stats = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            args,
            teacher_model=teacher_model,
            distill_teacher_model=distill_teacher_model,
            distill_anchor_model=distill_anchor_model,
            traj_teacher_model=traj_teacher_model,
            student_traj_hook=student_traj_hook,
            teacher_traj_hook=teacher_traj_hook,
            trajectory_config=trajectory_config,
            ecsi_anchor_model=ecsi_anchor_model,
        )
        global_step += int(epoch_stats["optimizer_steps"])
        validation_result = validate(
            model,
            valid_loader,
            device,
            args.model,
            args.sample_rate,
            max_batches=args.valid_batches,
            return_ec_sti_stats=args.model == "ec_sti",
            return_ecsi_stats=args.model == "ecsi",
            ec_gain_beta=args.ec_sti_gain_loss_beta,
        )
        ecsi_validation_stats = {}
        if args.model == "ec_sti":
            metrics, ec_sti_stats = validation_result
            print(
                "EC-STI validation: "
                f"alpha1={ec_sti_stats['ec_a1_mean']:.6f} "
                f"alpha2={ec_sti_stats['ec_a2_mean']:.6f} "
                f"pred_gain1={ec_sti_stats['ec_p1_mean']:.6f} "
                f"pred_gain2={ec_sti_stats['ec_p2_mean']:.6f} "
                f"gain_loss={ec_sti_stats['gain_prediction_loss']:.6f}"
            )
        elif args.model == "ecsi":
            metrics, ecsi_validation_stats = validation_result
            ec_sti_stats = {}
            print(
                "ECSI validation stages: "
                f"before={metrics['before_ecsi']['SI-SNRi']:.4f} "
                f"after_update={metrics['after_update']['SI-SNRi']:.4f} "
                f"after_consistency={metrics['final']['SI-SNRi']:.4f} "
                "target_consistency_lambda="
                f"{args.ecsi_final_consistency_lambda:.6f} "
                "effective_consistency_lambda="
                f"{ecsi_validation_stats['effective_consistency_lambda']:.6f}"
            )
        else:
            metrics = validation_result
            ec_sti_stats = {}
            ecsi_validation_stats = {}
        print(f"epoch={epoch} train_loss={loss:.4f}")
        print(
            f"grad_norm_before_clip={epoch_stats['grad_norm_before_clip']:.6f} "
            f"grad_clip_norm={epoch_stats['grad_clip_norm']:.6f} "
            f"optimizer_step_skipped={epoch_stats['optimizer_step_skipped']}"
        )
        print(
            f"epoch_seconds={epoch_stats['epoch_seconds']:.2f} "
            "train_examples_per_second="
            f"{epoch_stats['train_examples_per_second']:.2f} "
            f"optimizer_steps={epoch_stats['optimizer_steps']} "
            f"peak_cuda_memory_mb={epoch_stats['peak_cuda_memory_mb']:.2f}"
        )
        if args.model == "ecsi":
            fields = (
                "update_ratio", "identity_update_max_abs",
                "identity_update_mean_abs", "effective_consistency_lambda",
                "residual_ratio_before", "residual_ratio_after",
                "error_mean", "error_std", "error_p10", "error_p90",
                "analytic_error_mean", "analytic_error_std",
                "learned_error_residual_mean", "learned_error_residual_std",
                "residual_error_weight", "entropy_error_weight",
                "leakage_error_weight", "ecsi_update_scale",
                "leakage_mean", "entropy_mean",
                "final_consistency_error", "source_latent_negative_fraction",
                "hard_error_fraction", "update_gate_mean",
                "update_gate_hard_mean", "update_gate_easy_mean",
                "update_gate_hard_minus_easy", "delta_abs_mean",
                "delta_abs_hard_mean", "delta_abs_easy_mean",
                "delta_abs_hard_minus_easy", "update_budget_loss",
                "low_error_identity_loss", "hard_error_activation_reward",
                "hard_gate_margin_loss",
            )
            if epoch_stats.get("ecsi_diagnostic_batches", 0) <= 0:
                print("ECSI diagnostics unavailable before first validation")
            else:
                print(
                    "ECSI diagnostics: "
                    + " ".join(
                        f"{key}={epoch_stats.get(ecsi_stat_key(key), float('nan')):.6f}"
                        for key in fields
                    )
                    + f" nan_or_inf={not epoch_stats.get('ecsi_all_finite', True)}"
                )
                print(
                    f"waveform_loss={epoch_stats['ecsi_waveform_loss']:.6f} "
                    f"ecsi_error_loss={epoch_stats['ecsi_error_loss']:.6f} "
                    f"total_loss={epoch_stats['ecsi_total_loss']:.6f}"
                )
                print(
                    f"ecsi_update_mode={args.ecsi_update_mode} "
                    f"hard_error_q={args.ecsi_hard_error_q:.6f}"
                )
                print(
                    "ECSI S34 mechanism: "
                    + " ".join(
                        f"{key}={epoch_stats.get(key, 0.0):.6f}"
                        for key in S34_STAT_KEYS
                    )
                )
                print(
                    "ECSI anchor: "
                    f"anchor_enabled={epoch_stats['anchor_enabled']} "
                    f"anchor_interval={epoch_stats['anchor_interval']} "
                    f"easy_anchor_loss={epoch_stats['easy_anchor_loss']:.6f} "
                    f"global_anchor_loss={epoch_stats['global_anchor_loss']:.6f}"
                )
        if teacher_gap_enabled(args):
            print(
                "teacher_gap_loss="
                f"{epoch_stats['teacher_gap_loss']:.6f} "
                "teacher_gap_active_fraction="
                f"{epoch_stats['teacher_gap_active_fraction']:.4f} "
                "teacher_gap_mean_gap_active="
                f"{epoch_stats['teacher_gap_mean_gap_active']:.6f}"
            )
        if args.model == "srssn_ecsi":
            print(
                "SRSSN-ECSI diagnostics: "
                "srssn_ecsi_insert_position="
                f"{epoch_stats['srssn_ecsi_insert_position']} "
                "srssn_ecsi_control_mode="
                f"{epoch_stats['srssn_ecsi_control_mode']} "
                f"cscc_params={epoch_stats['cscc_params']} "
                f"selfcal_params={epoch_stats['selfcal_params']} "
                "selfcal_selected_hidden_channels="
                f"{epoch_stats['selfcal_selected_hidden_channels']} "
                f"selfcal_param_target={epoch_stats['selfcal_param_target']} "
                "selfcal_param_error_ratio="
                f"{epoch_stats['selfcal_param_error_ratio']:.6f} "
                "uses_cross_speaker_features="
                f"{epoch_stats['uses_cross_speaker_features']} "
                f"srssn_frozen={epoch_stats['srssn_frozen']} "
                "partial_unfreeze_enabled="
                f"{epoch_stats['partial_unfreeze_enabled']} "
                "unfreeze_refine_tail_epoch="
                f"{epoch_stats['unfreeze_refine_tail_epoch']} "
                "unfreeze_refine_tail_blocks="
                f"{epoch_stats['unfreeze_refine_tail_blocks']} "
                f"refine_tail_lr={epoch_stats['refine_tail_lr']} "
                "srssn_trainable_params="
                f"{epoch_stats['srssn_trainable_params']} "
                f"ecsi_trainable_params={epoch_stats['ecsi_trainable_params']} "
                "refine_tail_trainable_params="
                f"{epoch_stats['refine_tail_trainable_params']} "
                "forbidden_srssn_trainable_params="
                f"{epoch_stats['forbidden_srssn_trainable_params']} "
                f"srssn_grad_param_count={epoch_stats['srssn_grad_param_count']} "
                f"ecsi_grad_param_count={epoch_stats['ecsi_grad_param_count']} "
                "selfcal_grad_param_count="
                f"{epoch_stats['selfcal_grad_param_count']} "
                "refine_tail_grad_param_count="
                f"{epoch_stats['refine_tail_grad_param_count']} "
                "forbidden_srssn_grad_param_count="
                f"{epoch_stats['forbidden_srssn_grad_param_count']} "
                f"ecsi_update_ratio={epoch_stats['srssn_ecsi_update_ratio']:.6f} "
                f"ecsi_update_scale={epoch_stats['srssn_ecsi_update_scale']:.6f} "
                f"nan_or_inf={not epoch_stats['srssn_ecsi_all_finite']}"
            )
        if srssn_tailft_enabled(args):
            print(
                "V2-tailFT-only diagnostics: "
                f"tailft_enabled={epoch_stats['tailft_enabled']} "
                f"tailft_unfreeze_epoch={epoch_stats['tailft_unfreeze_epoch']} "
                f"tailft_unfreeze_blocks={epoch_stats['tailft_unfreeze_blocks']} "
                f"tailft_lr={epoch_stats['tailft_lr']} "
                "tailft_trainable_params="
                f"{epoch_stats['tailft_trainable_params']} "
                "forbidden_srssn_trainable_params="
                f"{epoch_stats['tailft_forbidden_srssn_trainable_params']} "
                f"tailft_grad_param_count={epoch_stats['tailft_grad_param_count']} "
                "forbidden_srssn_grad_param_count="
                f"{epoch_stats['tailft_forbidden_srssn_grad_param_count']}"
            )
        if distill_enabled(args):
            print(
                f"main_loss={epoch_stats['main_loss']:.6f} "
                f"distill_loss={epoch_stats['distill_loss']:.6f} "
                "distill_active_fraction="
                f"{epoch_stats['distill_active_fraction']:.4f} "
                "distill_mean_gap_active="
                f"{epoch_stats['distill_mean_gap_active']:.6f} "
                "distill_mean_gap_all="
                f"{epoch_stats['distill_mean_gap_all']:.6f}"
            )
        elif args.distill_mode == "none" or args.distill_loss_weight <= 0.0:
            print("distill_disabled=True")
        if trajectory_enabled(args):
            print(
                f"traj_loss={epoch_stats['traj_loss']:.6f} "
                f"traj_cos_block3={epoch_stats['traj_cos_block3']:.6f} "
                f"traj_cos_block4={epoch_stats['traj_cos_block4']:.6f} "
                f"traj_distill_weight={args.traj_distill_weight:.6f}"
            )
        else:
            print("traj_disabled=True")
        if args.model == "easr":
            print(
                f"easr_gate_bce={epoch_stats['easr_gate_bce']:.6f} "
                f"easr_gate_mean={epoch_stats['easr_gate_mean']:.4f} "
                f"easr_gate_positive_ratio={epoch_stats['easr_gate_positive_ratio']:.4f} "
                f"easr_budget_loss={epoch_stats['easr_budget_loss']:.6f} "
                f"easr_mix_loss={epoch_stats['easr_mix_loss']:.6f} "
                f"easr_residual_ratio={epoch_stats['easr_residual_ratio']:.6f} "
                f"easr_error_capture_ratio={epoch_stats['easr_error_capture_ratio']:.4f} "
                f"easr_soft_error_coverage={epoch_stats['easr_soft_error_coverage']:.4f}"
            )
        if args.model == "local_sparse_refiner":
            print(
                f"base_loss={epoch_stats['local_refiner_base_loss']:.6f} "
                f"refine_loss={epoch_stats['local_refiner_final_loss']:.6f} "
                f"residual_l1={epoch_stats['local_refiner_residual_l1']:.8f} "
                f"residual_ratio={epoch_stats['local_refiner_residual_ratio']:.8f}"
            )
        if args.model == "ec_sti":
            print(
                f"ec_sti_conditioning={args.ec_sti_conditioning} "
                f"gain_prediction_loss={epoch_stats['ec_sti_gain_prediction_loss']:.6f} "
                f"alpha_r1_train_mean={epoch_stats['ec_sti_a1_mean']:.6f} "
                f"alpha_r2_train_mean={epoch_stats['ec_sti_a2_mean']:.6f}"
            )
        rows = []
        if "coarse" in metrics:
            rows.append((f"{args.model}-{args.backbone}-coarse", metrics["coarse"]))
        rows.append((f"{args.model}-{args.backbone}-final", metrics["final"]))
        print(markdown_table(rows))
        if "coarse" in metrics:
            delta = metrics["final"]["SI-SNRi"] - metrics["coarse"]["SI-SNRi"]
            print(f"delta_final_minus_coarse_SI-SNRi={delta:.2f} dB")
        current_best = max(best, metrics["final"]["SI-SNRi"])
        for stage, values in metrics.items():
            history_row = {
                "seed": args.seed,
                "model_kind": args.model,
                "model_display_name": sti_display_name(cfg) if args.model == "sti" else args.model,
                "sti_profile": cfg.sti_profile if args.model in {"sti", "ec_sti"} else "",
                "sti_num_repeats": cfg.sti_num_repeats if args.model in {"sti", "ec_sti"} else "",
                "unique_dprnn_blocks": cfg.unique_dprnn_blocks if args.model in {"sti", "ec_sti"} else "",
                "total_dprnn_executions": cfg.total_dprnn_executions if args.model in {"sti", "ec_sti"} else "",
                "epoch": epoch,
                "stage": stage,
                "train_loss": loss,
                "validation_SI-SNRi": values["SI-SNRi"],
                "best_validation_SI-SNRi": current_best,
                "SI-SNRi_before_ecsi": (
                    metrics["before_ecsi"]["SI-SNRi"]
                    if args.model == "ecsi"
                    else ""
                ),
                "SI-SNRi_after_update": (
                    metrics["after_update"]["SI-SNRi"]
                    if args.model == "ecsi"
                    else ""
                ),
                "SI-SNRi_after_consistency": (
                    metrics["final"]["SI-SNRi"]
                    if args.model == "ecsi"
                    else ""
                ),
                "target_consistency_lambda": (
                    args.ecsi_final_consistency_lambda
                    if args.model == "ecsi"
                    else ""
                ),
                "effective_consistency_lambda": epoch_stats.get(
                    "ecsi_effective_consistency_lambda", ""
                ),
                "update_ratio": epoch_stats.get("ecsi_update_ratio", ""),
                "ecsi_update_mode": (
                    args.ecsi_update_mode if args.model == "ecsi" else ""
                ),
                "hard_error_q": (
                    args.ecsi_hard_error_q if args.model == "ecsi" else ""
                ),
                "hard_error_fraction": epoch_stats.get(
                    "ecsi_hard_error_fraction", ""
                ),
                "update_gate_mean": epoch_stats.get(
                    "ecsi_update_gate_mean", ""
                ),
                "update_gate_hard_mean": epoch_stats.get(
                    "ecsi_update_gate_hard_mean", ""
                ),
                "update_gate_easy_mean": epoch_stats.get(
                    "ecsi_update_gate_easy_mean", ""
                ),
                "update_gate_hard_minus_easy": epoch_stats.get(
                    "ecsi_update_gate_hard_minus_easy", ""
                ),
                "delta_abs_mean": epoch_stats.get(
                    "ecsi_delta_abs_mean", ""
                ),
                "delta_abs_hard_mean": epoch_stats.get(
                    "ecsi_delta_abs_hard_mean", ""
                ),
                "delta_abs_easy_mean": epoch_stats.get(
                    "ecsi_delta_abs_easy_mean", ""
                ),
                "delta_abs_hard_minus_easy": epoch_stats.get(
                    "ecsi_delta_abs_hard_minus_easy", ""
                ),
                "update_budget_loss": epoch_stats.get(
                    "ecsi_update_budget_loss", ""
                ),
                "low_error_identity_loss": epoch_stats.get(
                    "ecsi_low_error_identity_loss", ""
                ),
                "hard_error_activation_reward": epoch_stats.get(
                    "ecsi_hard_error_activation_reward", ""
                ),
                "hard_gate_margin_loss": epoch_stats.get(
                    "ecsi_hard_gate_margin_loss", ""
                ),
                **{
                    key: (
                        epoch_stats.get(key, 0.0)
                        if args.model == "ecsi"
                        else ""
                    )
                    for key in S34_STAT_KEYS
                },
                "learning_rate": args.lr,
                "ecsi_trunk_lr": args.ecsi_trunk_lr if args.model == "ecsi" else "",
                "ecsi_lr": args.ecsi_lr if args.model == "ecsi" else "",
                "waveform_loss": epoch_stats.get("ecsi_waveform_loss", ""),
                "ecsi_error_loss": epoch_stats.get("ecsi_error_loss", ""),
                "total_loss": epoch_stats.get("ecsi_total_loss", ""),
                "easy_anchor_loss": epoch_stats.get("easy_anchor_loss", ""),
                "global_anchor_loss": epoch_stats.get("global_anchor_loss", ""),
                "anchor_enabled": epoch_stats.get("anchor_enabled", ""),
                "anchor_interval": epoch_stats.get("anchor_interval", ""),
                "ecsi_update_scale": epoch_stats.get("ecsi_update_scale", ""),
                "ecsi_error_std": epoch_stats.get("ecsi_error_std", ""),
                "ecsi_analytic_error_std": epoch_stats.get("ecsi_analytic_error_std", ""),
                "grad_norm_before_clip": epoch_stats["grad_norm_before_clip"],
                "grad_clip_norm": epoch_stats["grad_clip_norm"],
                "optimizer_step_skipped": epoch_stats["optimizer_step_skipped"],
                "epoch_seconds": epoch_stats["epoch_seconds"],
                "train_examples_per_second": epoch_stats["train_examples_per_second"],
                "optimizer_steps": epoch_stats["optimizer_steps"],
                "peak_cuda_memory_mb": epoch_stats["peak_cuda_memory_mb"],
                "gate_learning_rate": args.ec_sti_gate_lr if args.model == "ec_sti" else "",
                "ec_sti_phase": ec_sti_phase if args.model == "ec_sti" else "",
                "ec_sti_conditioning": args.ec_sti_conditioning if args.model == "ec_sti" else "",
                "alpha_r1_mean": ec_sti_stats.get("ec_a1_mean", ""),
                "alpha_r1_std": ec_sti_stats.get("ec_a1_std", ""),
                "alpha_r1_min": ec_sti_stats.get("ec_a1_min", ""),
                "alpha_r1_max": ec_sti_stats.get("ec_a1_max", ""),
                "alpha_r2_mean": ec_sti_stats.get("ec_a2_mean", ""),
                "alpha_r2_std": ec_sti_stats.get("ec_a2_std", ""),
                "alpha_r2_min": ec_sti_stats.get("ec_a2_min", ""),
                "alpha_r2_max": ec_sti_stats.get("ec_a2_max", ""),
                "predicted_gain_r1_mean": ec_sti_stats.get("ec_p1_mean", ""),
                "predicted_gain_r1_std": ec_sti_stats.get("ec_p1_std", ""),
                "predicted_gain_r2_mean": ec_sti_stats.get("ec_p2_mean", ""),
                "predicted_gain_r2_std": ec_sti_stats.get("ec_p2_std", ""),
                "target_gain_r1_mean": ec_sti_stats.get("ec_t1_mean", ""),
                "target_gain_r1_std": ec_sti_stats.get("ec_t1_std", ""),
                "target_gain_r2_mean": ec_sti_stats.get("ec_t2_mean", ""),
                "target_gain_r2_std": ec_sti_stats.get("ec_t2_std", ""),
                "srssn_ecsi_insert_position": epoch_stats.get(
                    "srssn_ecsi_insert_position", ""
                ),
                "srssn_ecsi_control_mode": epoch_stats.get(
                    "srssn_ecsi_control_mode", ""
                ),
                "cscc_params": epoch_stats.get("cscc_params", ""),
                "selfcal_params": epoch_stats.get("selfcal_params", ""),
                "selfcal_selected_hidden_channels": epoch_stats.get(
                    "selfcal_selected_hidden_channels", ""
                ),
                "selfcal_param_target": epoch_stats.get(
                    "selfcal_param_target", ""
                ),
                "selfcal_param_error_ratio": epoch_stats.get(
                    "selfcal_param_error_ratio", ""
                ),
                "uses_cross_speaker_features": epoch_stats.get(
                    "uses_cross_speaker_features", ""
                ),
                "srssn_frozen": epoch_stats.get("srssn_frozen", ""),
                "partial_unfreeze_enabled": epoch_stats.get(
                    "partial_unfreeze_enabled", ""
                ),
                "unfreeze_refine_tail_epoch": epoch_stats.get(
                    "unfreeze_refine_tail_epoch", ""
                ),
                "unfreeze_refine_tail_blocks": epoch_stats.get(
                    "unfreeze_refine_tail_blocks", ""
                ),
                "refine_tail_lr": epoch_stats.get("refine_tail_lr", ""),
                "srssn_trainable_params": epoch_stats.get(
                    "srssn_trainable_params", ""
                ),
                "ecsi_trainable_params": epoch_stats.get(
                    "ecsi_trainable_params", ""
                ),
                "refine_tail_trainable_params": epoch_stats.get(
                    "refine_tail_trainable_params", ""
                ),
                "forbidden_srssn_trainable_params": epoch_stats.get(
                    "forbidden_srssn_trainable_params", ""
                ),
                "srssn_grad_param_count": epoch_stats.get(
                    "srssn_grad_param_count", ""
                ),
                "ecsi_grad_param_count": epoch_stats.get(
                    "ecsi_grad_param_count", ""
                ),
                "selfcal_grad_param_count": epoch_stats.get(
                    "selfcal_grad_param_count", ""
                ),
                "refine_tail_grad_param_count": epoch_stats.get(
                    "refine_tail_grad_param_count", ""
                ),
                "forbidden_srssn_grad_param_count": epoch_stats.get(
                    "forbidden_srssn_grad_param_count", ""
                ),
                "srssn_ecsi_update_ratio": epoch_stats.get(
                    "srssn_ecsi_update_ratio", ""
                ),
                "srssn_ecsi_update_scale": epoch_stats.get(
                    "srssn_ecsi_update_scale", ""
                ),
                "srssn_ecsi_nan_or_inf": (
                    not epoch_stats["srssn_ecsi_all_finite"]
                    if args.model == "srssn_ecsi"
                    else ""
                ),
                "tailft_enabled": epoch_stats.get("tailft_enabled", ""),
                "tailft_unfreeze_epoch": epoch_stats.get(
                    "tailft_unfreeze_epoch", ""
                ),
                "tailft_unfreeze_blocks": epoch_stats.get(
                    "tailft_unfreeze_blocks", ""
                ),
                "tailft_lr": epoch_stats.get("tailft_lr", ""),
                "tailft_trainable_params": epoch_stats.get(
                    "tailft_trainable_params", ""
                ),
                "tailft_forbidden_srssn_trainable_params": epoch_stats.get(
                    "tailft_forbidden_srssn_trainable_params", ""
                ),
                "tailft_grad_param_count": epoch_stats.get(
                    "tailft_grad_param_count", ""
                ),
                "tailft_forbidden_srssn_grad_param_count": epoch_stats.get(
                    "tailft_forbidden_srssn_grad_param_count", ""
                ),
                "gain_mae_r1": ec_sti_stats.get("gain_mae_r1", ""),
                "gain_mae_r2": ec_sti_stats.get("gain_mae_r2", ""),
                "gain_spearman_r1": ec_sti_stats.get("gain_spearman_r1", ""),
                "gain_spearman_r2": ec_sti_stats.get("gain_spearman_r2", ""),
                "gain_prediction_loss": ec_sti_stats.get("gain_prediction_loss", ""),
            }
            history_row.update({key: values[key] for key in METRIC_KEYS})
            history_rows.append(history_row)
        write_history_csv(history_csv, history_rows)
        plot_training_history(history_png, history_rows)
        selection_score = metrics["final"]["SI-SNRi"]
        if args.model in {"multiexit", "branch_multiexit"}:
            selection_score += (
                args.multiexit_early_select_weight
                * metrics["coarse"]["SI-SNRi"]
            )
            print(
                f"{args.model}_selection_score={selection_score:.4f} "
                f"(final={metrics['final']['SI-SNRi']:.4f}, "
                f"early={metrics['coarse']['SI-SNRi']:.4f})"
            )

        improved = selection_score > best
        if improved:
            best = selection_score
        if args.model == "ecsi":
            saved = save_ecsi_training_checkpoints(
                args.output_dir,
                model,
                cfg,
                args,
                optimizer,
                scaler,
                scheduler,
                epoch,
                global_step,
                best,
                history_rows,
                improved,
            )
            print(f"saved last checkpoint {saved['last']}")
            if improved:
                print(f"saved best checkpoint {saved['best']}")
                print(f"saved legacy best checkpoint {saved['legacy']}")
        elif improved:
            if not model_parameters_are_finite(model):
                raise RuntimeError(
                    "Refusing to save checkpoint because model parameters are non-finite"
                )
            save_checkpoint(
                out,
                model,
                cfg,
                args.model,
                epoch=epoch,
                best_metric=best,
                extra_config=checkpoint_config_from_args(args, cfg, model),
            )
    print(f"saved {out}")
    print(f"saved history {history_csv}")
    print(f"saved curves {history_png}")


if __name__ == "__main__":
    main()
