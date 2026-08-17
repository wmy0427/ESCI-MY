from types import SimpleNamespace

import torch

from common import build_model, make_srssn_ecsi_optimizer
from srssn import ModelConfig
from train_librimix import (
    configure_srssn_ecsi_partial_unfreeze_for_epoch,
    guard_srssn_ecsi_freeze,
    set_srssn_ecsi_trainable_state,
    srssn_ecsi_refine_tail_param_names,
)


def tiny_srssn_ecsi_config():
    return ModelConfig(
        model_kind="srssn_ecsi",
        num_speakers=2,
        backbone="dprnn",
        coarse_channels=8,
        coarse_kernel_size=4,
        coarse_stride=2,
        refine_channels=8,
        refine_kernel_size=2,
        refine_stride=1,
        refine_groups=2,
        bottleneck_channels=4,
        hidden_channels=4,
        chunk_size=4,
        num_blocks=2,
        nhead=1,
        srssn_ecsi_hidden_channels=8,
        srssn_ecsi_insert_position="before_refine",
    )


def make_model():
    torch.manual_seed(3407)
    return build_model("srssn_ecsi", tiny_srssn_ecsi_config())


def make_args(tail_names):
    return SimpleNamespace(
        model="srssn_ecsi",
        srssn_ecsi_freeze_srssn=True,
        srssn_ecsi_unfreeze_refine_tail_epoch=2,
        srssn_ecsi_unfreeze_refine_tail_blocks=1,
        srssn_ecsi_refine_tail_lr=1e-5,
        srssn_ecsi_refine_tail_weight_decay=0.0,
        srssn_ecsi_refine_tail_param_names=tail_names,
    )


def model_inputs():
    torch.manual_seed(1234)
    mixture = torch.randn(2, 64)
    target = torch.randn(2, 2, 64)
    return mixture, target


def named_parameter_dict(model):
    return dict(model.named_parameters())


def assert_no_forbidden_srssn_trainable(model, tail_names):
    tail_names = set(tail_names)
    for name, parameter in model.named_parameters():
        if name.startswith("ecsi_block.") or name in tail_names:
            continue
        assert not parameter.requires_grad, name


def assert_finite_gradients(parameters):
    checked = []
    for name, parameter in parameters:
        if parameter.grad is None:
            continue
        checked.append(name)
        assert torch.isfinite(parameter.grad).all(), name
    assert checked


def test_default_frozen_mode_has_zero_srssn_trainable_params():
    model = make_model()
    set_srssn_ecsi_trainable_state(model, [])
    breakdown = guard_srssn_ecsi_freeze(model, True)
    assert breakdown["srssn_trainable"] == 0
    assert breakdown["forbidden_srssn_trainable_params"] == 0
    assert breakdown["refine_tail_trainable_params"] == 0


def test_partial_unfreeze_epoch_schedule_opens_only_last_refine_block():
    model = make_model()
    tail_names = srssn_ecsi_refine_tail_param_names(model, 1)
    assert tail_names
    set_srssn_ecsi_trainable_state(model, [])
    optimizer, _ = make_srssn_ecsi_optimizer(
        model,
        lr=1e-4,
        ecsi_lr=1e-4,
        refine_tail_param_names=tail_names,
        refine_tail_lr=0.0,
    )
    args = make_args(tail_names)

    configure_srssn_ecsi_partial_unfreeze_for_epoch(model, optimizer, args, epoch=1)
    params = named_parameter_dict(model)
    assert all(not params[name].requires_grad for name in tail_names)
    assert_no_forbidden_srssn_trainable(model, tail_names)
    assert next(group for group in optimizer.param_groups if group["name"] == "refine_tail")["lr"] == 0.0

    configure_srssn_ecsi_partial_unfreeze_for_epoch(model, optimizer, args, epoch=2)
    assert all(params[name].requires_grad for name in tail_names)
    assert_no_forbidden_srssn_trainable(model, tail_names)
    assert next(group for group in optimizer.param_groups if group["name"] == "refine_tail")["lr"] == args.srssn_ecsi_refine_tail_lr

    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if name.startswith("coarse_separator.")
    )
    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if name.startswith("refine_separator.blocks.0.")
    )
    assert all(name.startswith("refine_separator.blocks.1.") for name in tail_names)
    breakdown = guard_srssn_ecsi_freeze(
        model,
        True,
        tail_names,
        partial_unfreeze_enabled=True,
        require_refine_tail_trainable=True,
    )
    assert breakdown["forbidden_srssn_trainable_params"] == 0
    assert breakdown["refine_tail_trainable_params"] > 0


def test_partial_unfreeze_gradients_before_and_after_unfreeze_epoch():
    model = make_model().train()
    tail_names = srssn_ecsi_refine_tail_param_names(model, 1)
    set_srssn_ecsi_trainable_state(model, [])
    optimizer, _ = make_srssn_ecsi_optimizer(
        model,
        lr=1e-4,
        ecsi_lr=1e-4,
        refine_tail_param_names=tail_names,
        refine_tail_lr=0.0,
    )
    args = make_args(tail_names)
    mixture, target = model_inputs()

    configure_srssn_ecsi_partial_unfreeze_for_epoch(model, optimizer, args, epoch=1)
    loss = (model(mixture, return_coarse=True, return_diagnostics=True)["final"] - target).abs().mean()
    loss.backward()
    assert_finite_gradients(
        (item for item in model.named_parameters() if item[0].startswith("ecsi_block."))
    )
    assert all(dict(model.named_parameters())[name].grad is None for name in tail_names)
    guard_srssn_ecsi_freeze(model, True, tail_names, partial_unfreeze_enabled=True)

    model.zero_grad(set_to_none=True)
    configure_srssn_ecsi_partial_unfreeze_for_epoch(model, optimizer, args, epoch=2)
    loss = (model(mixture, return_coarse=True, return_diagnostics=True)["final"] - target).abs().mean()
    loss.backward()
    assert_finite_gradients(
        (item for item in model.named_parameters() if item[0].startswith("ecsi_block."))
    )
    assert_finite_gradients(
        (item for item in model.named_parameters() if item[0] in set(tail_names))
    )
    breakdown = guard_srssn_ecsi_freeze(
        model,
        True,
        tail_names,
        partial_unfreeze_enabled=True,
        require_refine_tail_trainable=True,
    )
    assert breakdown["forbidden_srssn_trainable_params"] == 0
    assert breakdown["forbidden_srssn_grad_param_count"] == 0
    assert breakdown["refine_tail_grad_param_count"] > 0
