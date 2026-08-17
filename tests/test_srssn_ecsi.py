import torch
import pytest

from common import build_model, load_checkpoint, make_srssn_ecsi_optimizer, save_checkpoint
from evaluate_librimix import apply_ecsi_ablation_override
from srssn import ModelConfig
from train_librimix import guard_srssn_ecsi_freeze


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
        num_blocks=1,
        nhead=1,
        srssn_ecsi_hidden_channels=8,
        srssn_ecsi_insert_position="before_refine",
    )


def tiny_ecsi_config():
    return ModelConfig(
        model_kind="ecsi",
        num_speakers=2,
        backbone="dprnn",
        coarse_channels=8,
        coarse_kernel_size=4,
        coarse_stride=2,
        bottleneck_channels=4,
        hidden_channels=4,
        chunk_size=4,
        num_blocks=3,
        nhead=1,
        ecsi_num_repeats=1,
        ecsi_hidden_channels=8,
        ecsi_kernel_size=3,
        ecsi_dilations="1,2,4",
        ecsi_error_groups=1,
        ecsi_update_mode="residual_calibrated",
        ecsi_calibration_hidden=8,
    )


def model_inputs():
    torch.manual_seed(3407)
    mixture = torch.randn(2, 64)
    target = torch.randn(2, 2, 64)
    return mixture, target


def test_old_srssn_checkpoint_strict_loads_without_s39_fields(tmp_path):
    config = tiny_srssn_config()
    model = build_model("srssn", config)
    checkpoint = tmp_path / "old_srssn.pt"
    save_checkpoint(checkpoint, model, config, "srssn")
    payload = torch.load(checkpoint, map_location="cpu")
    for key in tuple(payload["config"]):
        if key.startswith("srssn_ecsi_"):
            payload["config"].pop(key)
    torch.save(payload, checkpoint)

    restored, _, kind = load_checkpoint(checkpoint)
    assert kind == "srssn"
    restored.load_state_dict(payload["state_dict"], strict=True)


def test_srssn_ecsi_forward():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config).eval()
    mixture, _ = model_inputs()
    with torch.no_grad():
        output = model(mixture, return_coarse=True)
    final, coarse = output
    assert final.shape == coarse.shape
    assert final.shape[:2] == (2, 2)
    assert torch.isfinite(final).all()


def test_freeze_srssn_true_freezes_original_srssn_parameters():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config)
    model.set_srssn_trainable(False)
    for name, parameter in model.named_parameters():
        if name.startswith("ecsi_block."):
            continue
        assert not parameter.requires_grad, name


def test_srssn_ecsi_parameters_remain_trainable_when_srssn_is_frozen():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config)
    model.set_srssn_trainable(False)
    ecsi_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("ecsi_block.")
    ]
    assert ecsi_parameters
    assert all(parameter.requires_grad for parameter in ecsi_parameters)


def test_srssn_ecsi_forward_backward_finite_with_frozen_srssn():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config).train()
    model.set_srssn_trainable(False)
    mixture, target = model_inputs()
    output = model(mixture, return_coarse=True, return_diagnostics=True)
    loss = (output["final"] - target).abs().mean()
    assert torch.isfinite(loss)
    loss.backward()

    checked = []
    bad = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None, name
            continue
        if parameter.grad is None:
            continue
        checked.append(name)
        if not torch.isfinite(parameter.grad).all():
            bad.append(name)
    assert checked
    assert not bad, bad


def test_srssn_ecsi_frozen_srssn_gets_no_gradients_after_backward():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config).train()
    model.set_srssn_trainable(False)
    mixture, target = model_inputs()
    output = model(mixture, return_coarse=True, return_diagnostics=True)
    loss = (output["final"] - target).abs().mean()
    loss.backward()

    srssn_bad = []
    ecsi_checked = []
    for name, parameter in model.named_parameters():
        if name.startswith("ecsi_block."):
            if parameter.grad is not None:
                ecsi_checked.append(name)
                assert torch.isfinite(parameter.grad).all(), name
            continue
        if parameter.grad is not None and parameter.grad.abs().sum() > 0:
            srssn_bad.append(name)
    assert not srssn_bad, srssn_bad
    assert ecsi_checked, "No ECSI parameters received gradients"


def test_srssn_ecsi_freeze_guard_raises_if_srssn_is_unfrozen():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config)
    model.set_srssn_trainable(False)
    guard_srssn_ecsi_freeze(model, True)
    for name, parameter in model.named_parameters():
        if not name.startswith("ecsi_block."):
            parameter.requires_grad_(True)
            break
    with pytest.raises(RuntimeError, match="freeze guard failed"):
        guard_srssn_ecsi_freeze(model, True)


def test_srssn_ecsi_parameter_increase_is_counted():
    config = tiny_srssn_config()
    srssn = build_model("srssn", config)
    srssn_ecsi = build_model("srssn_ecsi", config)
    srssn_params = sum(parameter.numel() for parameter in srssn.parameters())
    srssn_ecsi_params = sum(parameter.numel() for parameter in srssn_ecsi.parameters())
    breakdown = srssn_ecsi.parameter_breakdown()
    assert srssn_ecsi_params > srssn_params
    assert breakdown["srssn"] == srssn_params
    assert breakdown["ecsi"] == srssn_ecsi_params - srssn_params


def test_srssn_ecsi_optimizer_groups_separate_ecsi_lr():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config)
    model.set_srssn_trainable(False)
    optimizer, info = make_srssn_ecsi_optimizer(model, lr=1e-3, ecsi_lr=1e-4)
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["name"] == "ecsi"
    assert info["srssn_trainable"] == 0
    assert info["ecsi_trainable"] == info["ecsi_params"]


def test_original_srssn_forward_path_is_unchanged():
    config = tiny_srssn_config()
    original = build_model("srssn", config).eval()
    restored = build_model("srssn", config).eval()
    restored.load_state_dict(original.state_dict(), strict=True)
    mixture, _ = model_inputs()
    with torch.no_grad():
        expected = original(mixture)
        actual = restored(mixture)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_srssn_ecsi_ablation_override_full():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config)
    result = apply_ecsi_ablation_override(model, config, "srssn_ecsi", "full")
    assert result == "full"
    assert model.ecsi_block.ablation == "full"
    assert model.srssn_ecsi_bypass_ecsi is False


def test_srssn_ecsi_ablation_override_no_competition():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config)
    result = apply_ecsi_ablation_override(
        model,
        config,
        "srssn_ecsi",
        "no_competition",
    )
    assert result == "no_competition"
    assert model.ecsi_block.ablation == "no_competition"
    assert model.srssn_ecsi_bypass_ecsi is False


def test_srssn_ecsi_ablation_override_no_error():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config)
    result = apply_ecsi_ablation_override(model, config, "srssn_ecsi", "no_error")
    assert result == "no_error_map"
    assert model.ecsi_block.ablation == "no_error_map"
    assert model.srssn_ecsi_bypass_ecsi is False


@pytest.mark.parametrize("mode", ["bypass_ecsi", "srssn_only"])
def test_srssn_ecsi_ablation_override_bypass_modes(mode):
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config)
    result = apply_ecsi_ablation_override(model, config, "srssn_ecsi", mode)
    assert result == mode
    assert model.srssn_ecsi_bypass_ecsi is True


def test_srssn_ecsi_bypass_output_shape_and_skips_ecsi_update():
    config = tiny_srssn_config()
    model = build_model("srssn_ecsi", config).eval()
    model.set_srssn_ecsi_bypass(True)
    called = {"ecsi": False}

    def fail_if_called(*args, **kwargs):
        called["ecsi"] = True
        raise AssertionError("ECSI block should be bypassed")

    model.ecsi_block.forward = fail_if_called
    mixture, _ = model_inputs()
    with torch.no_grad():
        final, coarse = model(mixture, return_coarse=True)
    assert called["ecsi"] is False
    assert final.shape == coarse.shape
    assert final.shape[:2] == (2, 2)


def test_plain_ecsi_ablation_override_still_works():
    config = tiny_ecsi_config()
    model = build_model("ecsi", config)
    result = apply_ecsi_ablation_override(model, config, "ecsi", "no_competition")
    assert result == "no_competition"
    assert model.ecsi_block.ablation == "no_competition"
    with pytest.raises(ValueError, match="only valid for srssn_ecsi"):
        apply_ecsi_ablation_override(model, config, "ecsi", "srssn_only")
