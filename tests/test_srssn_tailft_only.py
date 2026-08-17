from types import SimpleNamespace

import torch

from common import build_model, make_srssn_tailft_optimizer
from srssn import ModelConfig
from train_librimix import (
    configure_srssn_tailft_for_epoch,
    guard_srssn_tailft,
    set_srssn_tailft_trainable_state,
    srssn_tailft_enabled,
    srssn_tailft_param_names,
)


def tiny_srssn_config():
    return ModelConfig(
        model_kind="srssn",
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
    )


def make_model():
    torch.manual_seed(3407)
    return build_model("srssn", tiny_srssn_config())


def make_args(tail_names, enabled=True):
    return SimpleNamespace(
        model="srssn",
        srssn_tailft_enable=enabled,
        srssn_tailft_unfreeze_epoch=2,
        srssn_tailft_unfreeze_blocks=1,
        srssn_tailft_lr=1e-5,
        srssn_tailft_weight_decay=0.0,
        srssn_tailft_param_names=tail_names,
    )


def model_inputs():
    torch.manual_seed(1234)
    mixture = torch.randn(2, 64)
    target = torch.randn(2, 2, 64)
    return mixture, target


def assert_no_forbidden_trainable(model, tail_names):
    tail_names = set(tail_names)
    for name, parameter in model.named_parameters():
        if name in tail_names:
            continue
        assert not parameter.requires_grad, name


def assert_finite_gradients(named_parameters):
    checked = []
    for name, parameter in named_parameters:
        if parameter.grad is None:
            continue
        checked.append(name)
        assert torch.isfinite(parameter.grad).all(), name
    assert checked


def test_default_tailft_disabled_leaves_srssn_behavior_unchanged():
    args = make_args([], enabled=False)
    assert srssn_tailft_enabled(args) is False
    model = make_model().eval()
    assert all(parameter.requires_grad for parameter in model.parameters())
    mixture, _ = model_inputs()
    with torch.no_grad():
        output = model(mixture, return_coarse=True)
    final, coarse = output
    assert final.shape == coarse.shape
    assert final.shape[:2] == (2, 2)


def test_tailft_epoch_schedule_opens_only_last_refine_block():
    model = make_model()
    tail_names = srssn_tailft_param_names(model, 1)
    assert tail_names
    set_srssn_tailft_trainable_state(model, [])
    optimizer, _ = make_srssn_tailft_optimizer(
        model,
        tail_param_names=tail_names,
        tail_lr=0.0,
    )
    args = make_args(tail_names)

    configure_srssn_tailft_for_epoch(model, optimizer, args, epoch=1)
    params = dict(model.named_parameters())
    assert all(not params[name].requires_grad for name in tail_names)
    assert_no_forbidden_trainable(model, tail_names)
    assert next(group for group in optimizer.param_groups if group["name"] == "tailft")["lr"] == 0.0

    configure_srssn_tailft_for_epoch(model, optimizer, args, epoch=2)
    assert all(params[name].requires_grad for name in tail_names)
    assert_no_forbidden_trainable(model, tail_names)
    assert next(group for group in optimizer.param_groups if group["name"] == "tailft")["lr"] == args.srssn_tailft_lr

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
    state = guard_srssn_tailft(
        model,
        tail_names,
        require_tailft_trainable=True,
    )
    assert state["forbidden_srssn_trainable_params"] == 0
    assert state["tailft_trainable_params"] > 0


def test_tailft_gradients_only_after_unfreeze_and_only_tail_params():
    model = make_model().train()
    tail_names = srssn_tailft_param_names(model, 1)
    set_srssn_tailft_trainable_state(model, [])
    optimizer, _ = make_srssn_tailft_optimizer(
        model,
        tail_param_names=tail_names,
        tail_lr=0.0,
    )
    args = make_args(tail_names)
    mixture, target = model_inputs()

    configure_srssn_tailft_for_epoch(model, optimizer, args, epoch=1)
    output = model(mixture, return_coarse=True)
    loss = (output[0] - target).abs().mean()
    assert not loss.requires_grad
    assert all(parameter.grad is None for parameter in model.parameters())
    guard_srssn_tailft(model, tail_names)

    configure_srssn_tailft_for_epoch(model, optimizer, args, epoch=2)
    output = model(mixture, return_coarse=True)
    loss = (output[0] - target).abs().mean()
    assert loss.requires_grad
    loss.backward()

    named = dict(model.named_parameters())
    assert_finite_gradients((item for item in model.named_parameters() if item[0] in set(tail_names)))
    assert all(
        named[name].grad is None
        for name in named
        if name not in set(tail_names)
    )
    state = guard_srssn_tailft(
        model,
        tail_names,
        require_tailft_trainable=True,
    )
    assert state["forbidden_srssn_trainable_params"] == 0
    assert state["forbidden_srssn_grad_param_count"] == 0
    assert state["tailft_grad_param_count"] > 0
