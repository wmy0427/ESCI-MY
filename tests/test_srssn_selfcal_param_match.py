from types import SimpleNamespace

import torch

from common import build_model, load_checkpoint, make_srssn_ecsi_optimizer, save_checkpoint
from srssn import ModelConfig, SelfCalibrationBlock
from train_librimix import (
    configure_srssn_ecsi_partial_unfreeze_for_epoch,
    guard_srssn_ecsi_freeze,
    set_srssn_ecsi_trainable_state,
    srssn_ecsi_refine_tail_param_names,
)


def config(control_mode="cscc", channels=8, target_params=0):
    return ModelConfig(
        model_kind="srssn_ecsi",
        num_speakers=2,
        backbone="dprnn",
        coarse_channels=channels,
        coarse_kernel_size=4,
        coarse_stride=2,
        refine_channels=channels,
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
        srssn_ecsi_control_mode=control_mode,
        srssn_selfcal_target_params=target_params,
        srssn_selfcal_param_tolerance=0.03,
    )


def test_cscc_and_selfcal_modes_build_and_forward():
    mixture = torch.randn(2, 64)
    for mode in ("cscc", "self_calibration"):
        model = build_model("srssn_ecsi", config(mode)).eval()
        with torch.no_grad():
            final, coarse = model(mixture, return_coarse=True)
        assert final.shape == coarse.shape == (2, 2, 64)
        assert torch.isfinite(final).all()


def test_selfcal_parameter_match_for_paper_width():
    target = 195524
    model = build_model(
        "srssn_ecsi",
        config("self_calibration", channels=256, target_params=target),
    )
    summary = model.control_summary()
    assert summary["selfcal_selected_hidden_channels"] == 155
    assert summary["selfcal_params"] == sum(
        parameter.numel() for parameter in model.ecsi_block.parameters()
    )
    assert summary["selfcal_param_error_ratio"] <= 0.03
    assert summary["uses_cross_speaker_features"] is False


def test_selfcal_is_strictly_speaker_independent():
    torch.manual_seed(3407)
    block = SelfCalibrationBlock(8, hidden_channels=16).eval()
    states = torch.randn(2, 2, 8, 20)
    changed = states.clone()
    changed[:, 1] = torch.randn_like(changed[:, 1]) * 100.0
    with torch.no_grad():
        original_output = block(states)
        changed_output = block(changed)
    torch.testing.assert_close(
        original_output[:, 0],
        changed_output[:, 0],
        atol=0,
        rtol=0,
    )


def test_selfcal_checkpoint_rebuilds_from_saved_config(tmp_path):
    cfg = config("self_calibration", target_params=1521)
    model = build_model("srssn_ecsi", cfg)
    checkpoint = tmp_path / "selfcal.pt"
    save_checkpoint(checkpoint, model, cfg, "srssn_ecsi")
    restored, restored_config, kind = load_checkpoint(checkpoint)
    assert kind == "srssn_ecsi"
    assert restored_config.srssn_ecsi_control_mode == "self_calibration"
    assert isinstance(restored.ecsi_block, SelfCalibrationBlock)
    restored.load_state_dict(model.state_dict(), strict=True)


def test_selfcal_reuses_s39c_partial_unfreeze_schedule():
    model = build_model(
        "srssn_ecsi", config("self_calibration", target_params=1521)
    )
    tail_names = srssn_ecsi_refine_tail_param_names(model, 1)
    set_srssn_ecsi_trainable_state(model, [])
    optimizer, _ = make_srssn_ecsi_optimizer(
        model,
        lr=1e-4,
        ecsi_lr=1e-4,
        refine_tail_param_names=tail_names,
        refine_tail_lr=0.0,
    )
    args = SimpleNamespace(
        model="srssn_ecsi",
        srssn_ecsi_freeze_srssn=True,
        srssn_ecsi_unfreeze_refine_tail_epoch=2,
        srssn_ecsi_unfreeze_refine_tail_blocks=1,
        srssn_ecsi_refine_tail_lr=1e-5,
        srssn_ecsi_refine_tail_weight_decay=0.0,
        srssn_ecsi_refine_tail_param_names=tail_names,
    )
    configure_srssn_ecsi_partial_unfreeze_for_epoch(
        model, optimizer, args, epoch=1
    )
    assert all(not dict(model.named_parameters())[name].requires_grad for name in tail_names)
    configure_srssn_ecsi_partial_unfreeze_for_epoch(
        model, optimizer, args, epoch=2
    )
    assert all(dict(model.named_parameters())[name].requires_grad for name in tail_names)
    state = guard_srssn_ecsi_freeze(
        model,
        True,
        tail_names,
        partial_unfreeze_enabled=True,
        require_refine_tail_trainable=True,
    )
    assert state["forbidden_srssn_trainable_params"] == 0
