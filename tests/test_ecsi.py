import torch
import pytest
from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from common import (
    build_model,
    load_baseline_into_ecsi,
    load_b4_into_ecsi,
    load_checkpoint,
    make_ecsi_optimizer,
    save_checkpoint,
)
from srssn import ECSIBlock, ModelConfig
from srssn.ecsi import (
    ResidualCalibratedUpdate,
    _masked_mean,
    center_time_residual,
)
from train_librimix import (
    amp_optimizer_step,
    configure_ecsi_consistency_for_epoch,
    dataloader_kwargs,
    ecsi_consistency_lambda_for_epoch,
    parse_args,
    restore_full_training_state,
    save_ecsi_training_checkpoints,
    strict_load_resume_weights,
    validate,
)


def cfg(
    speakers=2,
    repeats=1,
    ablation="full",
    error_mode="analytic_only",
    bypass=False,
    update_mode="basic",
):
    return ModelConfig(
        model_kind="ecsi", num_speakers=speakers, backbone="dprnn",
        coarse_channels=8, coarse_kernel_size=4, coarse_stride=2,
        bottleneck_channels=4, hidden_channels=4, chunk_size=4,
        num_blocks=3, nhead=1, ecsi_num_repeats=repeats,
        ecsi_hidden_channels=8, ecsi_kernel_size=3,
        ecsi_dilations="1,2,4", ecsi_error_groups=1,
        ecsi_consistency_lambda=0.5, ecsi_ablation=ablation,
        ecsi_final_consistency_lambda=0.5,
        ecsi_consistency_warmup_epochs=5,
        ecsi_freeze_trunk_epochs=3,
        ecsi_error_mode=error_mode,
        ecsi_bypass=bypass,
        ecsi_update_mode=update_mode,
        ecsi_hard_error_q=0.75,
        ecsi_hard_loss_weight=0.05,
        ecsi_update_budget_weight=0.01,
        ecsi_low_error_identity_weight=0.02,
        ecsi_calibration_hidden=8,
        ecsi_hard_gate_margin=0.05,
    )


def block_inputs(speakers=2):
    torch.manual_seed(3407)
    mixture = torch.randn(2, 8, 17)
    states = torch.randn(2, speakers, 8, 17)
    probabilities = torch.softmax(torch.randn(2, speakers, 8, 17), dim=1)
    return mixture, states, probabilities


@pytest.mark.parametrize("speakers", [2, 3])
def test_ecsi_block_shape_and_permutation_equivariance(speakers):
    block = ECSIBlock(8, 8, 3, (1, 2, 4), 1, 0.5, "full").eval()
    mixture, states, probabilities = block_inputs(speakers)
    permutation = torch.randperm(speakers)
    with torch.no_grad():
        expected = block(mixture, states, probabilities, final_iteration=True)
        actual = block(
            mixture,
            states[:, permutation],
            probabilities[:, permutation],
            final_iteration=True,
        )
    assert actual.shape == states.shape
    torch.testing.assert_close(actual, expected[:, permutation], atol=1e-6, rtol=1e-6)


def test_final_mixture_consistency():
    block = ECSIBlock(8, 8).eval()
    mixture, states, probabilities = block_inputs(2)
    with torch.no_grad():
        output = block(
            mixture,
            states,
            probabilities,
            final_iteration=True,
            consistency_lambda=1.0,
        )
    assert float((mixture - output.sum(dim=1)).abs().max()) < 1e-5


def test_repeats_share_parameters_and_module():
    models = [build_model("ecsi", cfg(repeats=value)) for value in (0, 1, 2)]
    counts = [sum(parameter.numel() for parameter in model.parameters()) for model in models]
    assert counts[0] == counts[1] == counts[2]
    assert all(not key.startswith("ecsi_blocks.") for key in models[2].state_dict())
    calls = []
    handle = models[2].ecsi_block.register_forward_hook(lambda *args: calls.append(id(models[2].ecsi_block)))
    models[2](torch.randn(1, 64)); handle.remove()
    assert calls == [id(models[2].ecsi_block)] * 3


def test_ecsi_optimizer_grouping_is_exact_for_all_repeats():
    counts = []
    for repeats in (0, 1, 2):
        model = build_model("ecsi", cfg(repeats=repeats))
        optimizer, info = make_ecsi_optimizer(
            model,
            trunk_lr=5e-4,
            ecsi_lr=1e-3,
        )
        groups = optimizer.param_groups
        assert len(groups) == 2
        assert groups[0]["name"] == "ecsi_trunk"
        assert groups[1]["name"] == "ecsi_module"
        assert info["trunk"] > 0
        assert info["ecsi"] > 0
        group_ids = [
            {id(parameter) for parameter in group["params"]}
            for group in groups
        ]
        assert group_ids[0].isdisjoint(group_ids[1])
        trainable_ids = {
            id(parameter) for parameter in model.parameters() if parameter.requires_grad
        }
        assert group_ids[0] | group_ids[1] == trainable_ids
        counts.append(info["ecsi"])
    assert counts[0] == counts[1] == counts[2]


def test_ablations_keep_structure_and_equivariance():
    full = ECSIBlock(8, 8, ablation="full").eval()
    no_error = ECSIBlock(8, 8, ablation="no_error_map").eval()
    assert sum(p.numel() for p in full.parameters()) == sum(p.numel() for p in no_error.parameters())
    no_comp = ECSIBlock(8, 8, ablation="no_competition").eval()
    mixture, states, probabilities = block_inputs(3)
    permutation = torch.tensor([2, 0, 1])
    with torch.no_grad():
        expected = no_comp(mixture, states, probabilities, True)
        actual = no_comp(mixture, states[:, permutation], probabilities[:, permutation], True)
    torch.testing.assert_close(actual, expected[:, permutation], atol=1e-6, rtol=1e-6)


def test_analytic_error_map_is_finite_variable_and_equivariant():
    block = ECSIBlock(8, 8).eval()
    mixture, states, probabilities = block_inputs(3)
    ramp = torch.linspace(-1.0, 1.0, states.size(-1))
    states = states + ramp.view(1, 1, 1, -1)
    permutation = torch.tensor([2, 0, 1])
    with torch.no_grad():
        _, diagnostics = block(
            mixture,
            states,
            probabilities,
            final_iteration=False,
            return_diagnostics=True,
            return_full_maps=True,
        )
        _, permuted = block(
            mixture,
            states[:, permutation],
            probabilities[:, permutation],
            final_iteration=False,
            return_diagnostics=True,
            return_full_maps=True,
        )
    error = diagnostics["error_map"].float()
    analytic = diagnostics["analytic_error_map"].float()
    assert torch.isfinite(error).all()
    assert torch.isfinite(analytic).all()
    assert float(error.std(dim=-1, unbiased=False).mean()) > 0.0
    assert float(analytic.std(dim=-1, unbiased=False).mean()) > 0.0
    torch.testing.assert_close(
        permuted["error_map"],
        diagnostics["error_map"][:, permutation],
        atol=1e-6,
        rtol=1e-6,
    )

    constant = torch.zeros_like(states)
    with torch.no_grad():
        _, constant_diagnostics = block(
            mixture * 0,
            constant,
            torch.full_like(probabilities, 1.0 / probabilities.size(1)),
            final_iteration=False,
            return_diagnostics=True,
            return_full_maps=True,
        )
    assert torch.isfinite(constant_diagnostics["error_map"]).all()


def test_analytic_only_disables_learned_residual_and_error_loss():
    block = ECSIBlock(8, 8, error_mode="analytic_only").train()
    mixture, states, probabilities = block_inputs(2)
    _, diagnostics = block(
        mixture,
        states,
        probabilities,
        final_iteration=False,
        return_diagnostics=True,
    )
    loss = diagnostics["_ecsi_error_loss_for_backward"]
    assert float(loss.detach()) == 0.0
    assert block.error_estimator.net is None
    with torch.no_grad():
        _, full = block(
            mixture,
            states,
            probabilities,
            return_diagnostics=True,
            return_full_maps=True,
        )
    torch.testing.assert_close(
        full["learned_error_residual_map"],
        torch.zeros_like(full["learned_error_residual_map"]),
        atol=0,
        rtol=0,
    )


def test_centered_learned_residual_removes_time_constant_input():
    constant = torch.randn(2, 3, 4, 1).expand(-1, -1, -1, 17)
    centered = center_time_residual(constant)
    torch.testing.assert_close(centered, torch.zeros_like(centered), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        centered.mean(dim=-1),
        torch.zeros_like(centered.mean(dim=-1)),
        atol=1e-6,
        rtol=0,
    )


class _RecordingScaler:
    def __init__(self, events):
        self.events = events

    def is_enabled(self):
        return False

    def unscale_(self, optimizer):
        self.events.append("unscale")

    def step(self, optimizer):
        self.events.append("step")
        optimizer.step()

    def update(self, new_scale=None):
        self.events.append("update")


def test_amp_optimizer_step_unscales_before_clipping(monkeypatch):
    events = []
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.randn(2, 3)).sum().backward()
    original_clip = torch.nn.utils.clip_grad_norm_

    def recorded_clip(parameters, max_norm):
        events.append("clip")
        return original_clip(parameters, max_norm)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recorded_clip)
    result = amp_optimizer_step(
        model, optimizer, _RecordingScaler(events), grad_clip_norm=1.0
    )
    assert events == ["unscale", "clip", "step", "update"]
    assert not result["optimizer_step_skipped"]


def test_nonfinite_gradient_skips_optimizer_step():
    events = []
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    before = model.weight.detach().clone()
    model.weight.grad = torch.full_like(model.weight, float("inf"))
    result = amp_optimizer_step(
        model, optimizer, _RecordingScaler(events), grad_clip_norm=1.0
    )
    assert result["optimizer_step_skipped"]
    assert events == ["unscale", "update"]
    torch.testing.assert_close(model.weight, before)
    assert model.weight.grad is None


def test_no_consistency_does_not_force_projection():
    block = ECSIBlock(8, 8, ablation="no_consistency").eval()
    mixture, states, probabilities = block_inputs(2)
    with torch.no_grad():
        output = block(mixture, states, probabilities, final_iteration=True)
    assert float((mixture - output.sum(dim=1)).abs().max()) > 1e-4


def test_autocast_output_is_finite():
    block = ECSIBlock(8, 8).eval()
    mixture, states, probabilities = block_inputs(2)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = block(mixture, states, probabilities, final_iteration=True)
    assert torch.isfinite(output).all()


def test_bounded_update_scale_roundtrip(tmp_path):
    config = cfg()
    model = build_model("ecsi", config)
    initial = float(model.ecsi_block.update_scale().detach())
    assert initial == pytest.approx(0.08, abs=1e-6)
    with torch.no_grad():
        model.ecsi_block.raw_update_scale.fill_(100.0)
    assert 0.02 <= float(model.ecsi_block.update_scale().detach()) <= 0.20
    with torch.no_grad():
        model.ecsi_block.raw_update_scale.fill_(-100.0)
    assert 0.02 <= float(model.ecsi_block.update_scale().detach()) <= 0.20

    path = tmp_path / "scale.pt"
    save_checkpoint(path, model, config, "ecsi")
    restored, _, _ = load_checkpoint(path)
    torch.testing.assert_close(
        restored.ecsi_block.raw_update_scale,
        model.ecsi_block.raw_update_scale,
        atol=0,
        rtol=0,
    )


def test_checkpoint_roundtrip(tmp_path):
    config = cfg()
    model = build_model("ecsi", config).eval()
    path = tmp_path / "ecsi.pt"
    save_checkpoint(path, model, config, "ecsi")
    restored, restored_config, kind = load_checkpoint(path)
    waveform = torch.randn(1, 64)
    with torch.no_grad():
        expected = model(waveform)
        actual = restored.eval()(waveform)
    assert kind == "ecsi" and restored_config.ecsi_num_repeats == 1
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _make_b3_checkpoint(tmp_path):
    baseline_config = cfg()
    baseline_config.model_kind = "baseline"
    baseline_config.num_blocks = 3
    baseline_config.baseline_repeat_last_block = 0
    torch.manual_seed(3407)
    baseline = build_model("baseline", baseline_config).eval()
    checkpoint = tmp_path / "b3.pt"
    save_checkpoint(checkpoint, baseline, baseline_config, "baseline")
    return baseline, checkpoint


def test_b3_checkpoint_load_is_complete_and_reported(tmp_path):
    baseline, checkpoint = _make_b3_checkpoint(tmp_path)
    model = build_model("ecsi", cfg())
    report = load_baseline_into_ecsi(model, checkpoint)
    assert report["loaded_tensor_count"] == len(baseline.state_dict())
    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    assert report["shape_mismatches"] == []
    assert report["loaded_encoder_count"] > 0
    assert report["loaded_separator_count"] > 0
    assert report["loaded_projection_count"] > 0
    assert report["loaded_decoder_count"] > 0
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)


def test_bypass_and_identity_consistency_zero_preserve_b3(tmp_path):
    baseline, checkpoint = _make_b3_checkpoint(tmp_path)
    model = build_model("ecsi", cfg()).eval()
    load_baseline_into_ecsi(model, checkpoint)
    waveform = torch.randn(2, 64)
    error_calls = []
    handle = model.ecsi_block.error_estimator.register_forward_hook(
        lambda *unused: error_calls.append(1)
    )
    with torch.no_grad():
        expected = baseline(waveform)
        bypass = model(waveform, bypass=True)
        identity = model(waveform, bypass=False, consistency_lambda=0.0)
    handle.remove()
    assert error_calls == [1] * model.num_executions
    with torch.no_grad():
        stages = model(
            waveform,
            bypass=False,
            consistency_lambda=0.0,
            return_diagnostics=True,
            return_stage_waveforms=True,
        )
    torch.testing.assert_close(bypass, expected, atol=1e-7, rtol=0)
    torch.testing.assert_close(identity, expected, atol=1e-7, rtol=0)
    torch.testing.assert_close(
        stages["after_consistency"],
        stages["after_update"],
        atol=0,
        rtol=0,
    )


def test_zero_initialized_update_projection_is_identity():
    block = ECSIBlock(8, 8, error_mode="analytic_only").eval()
    torch.testing.assert_close(
        block.competition.output_projection.weight,
        torch.zeros_like(block.competition.output_projection.weight),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        block.competition.output_projection.bias,
        torch.zeros_like(block.competition.output_projection.bias),
        atol=0,
        rtol=0,
    )
    mixture, states, probabilities = block_inputs(2)
    with torch.no_grad():
        output, diagnostics = block(
            mixture,
            states,
            probabilities,
            return_diagnostics=True,
            consistency_lambda=0.0,
        )
    torch.testing.assert_close(output, states, atol=1e-7, rtol=0)
    assert float(diagnostics["identity_update_max_abs"]) < 1e-6
    assert float(diagnostics["identity_update_mean_abs"]) < 1e-6


def test_consistency_warmup_values():
    values = [
        ecsi_consistency_lambda_for_epoch(epoch, 5, 0.5)
        for epoch in range(0, 7)
    ]
    assert values == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.5])
    assert ecsi_consistency_lambda_for_epoch(1, 0, 0.5) == 0.5


@pytest.mark.parametrize(
    ("epoch", "expected"),
    [(0, 0.0), (1, 0.1), (2, 0.2), (5, 0.5)],
)
def test_epoch_consistency_schedule_endpoints(epoch, expected):
    assert ecsi_consistency_lambda_for_epoch(epoch, 5, 0.5) == pytest.approx(
        expected
    )


def test_validation_uses_the_training_epoch_consistency_lambda():
    model = build_model("ecsi", cfg()).eval()
    effective = configure_ecsi_consistency_for_epoch(model, 2, 5, 0.5)
    mixture = torch.randn(2, 64)
    target = torch.randn(2, 2, 64)
    loader = DataLoader(TensorDataset(mixture, target), batch_size=1)
    _, stats = validate(
        model,
        loader,
        torch.device("cpu"),
        "ecsi",
        sample_rate=8000,
        max_batches=1,
        return_ecsi_stats=True,
    )
    assert effective == pytest.approx(0.2)
    assert stats["effective_consistency_lambda"] == pytest.approx(0.2)
    assert model.effective_consistency_lambda == pytest.approx(0.2)


def test_checkpoint_restores_error_mode_warmup_and_freeze(tmp_path):
    config = cfg(error_mode="analytic_plus_learned", bypass=True)
    config.ecsi_consistency_warmup_epochs = 7
    config.ecsi_freeze_trunk_epochs = 4
    config.ecsi_final_consistency_lambda = 0.4
    model = build_model("ecsi", config)
    checkpoint = tmp_path / "ecsi_config.pt"
    save_checkpoint(checkpoint, model, config, "ecsi")
    restored, restored_config, kind = load_checkpoint(checkpoint)
    assert kind == "ecsi"
    assert restored_config.ecsi_error_mode == "analytic_plus_learned"
    assert restored_config.ecsi_consistency_warmup_epochs == 7
    assert restored_config.ecsi_freeze_trunk_epochs == 4
    assert restored_config.ecsi_final_consistency_lambda == pytest.approx(0.4)
    assert restored_config.ecsi_bypass is True
    assert restored.bypass is True


def test_checkpoint_can_store_complete_training_config(tmp_path):
    config = cfg()
    model = build_model("ecsi", config)
    path = tmp_path / "complete_config.pt"
    extra = {
        "model": "ecsi",
        "epochs": 1,
        "max_train_batches": 5,
        "valid_batches": 2,
        "batch_size": 1,
        "accum_steps": 4,
        "lr": 1e-3,
        "learning_rate": 1e-3,
        "ecsi_trunk_lr": 5e-4,
        "ecsi_lr": 1e-3,
        "ecsi_error_loss_weight": 0.02,
    }
    save_checkpoint(path, model, config, "ecsi", extra_config=extra)
    payload = torch.load(path, map_location="cpu")
    for key in extra:
        assert key in payload["config"]
    restored, _, kind = load_checkpoint(path)
    assert kind == "ecsi"
    assert isinstance(restored, type(model))


def _training_args(config):
    return SimpleNamespace(
        model="ecsi",
        lr=1e-3,
        seed=3407,
        ecsi_trunk_lr=5e-4,
        ecsi_lr=1e-3,
        ecsi_error_loss_weight=0.02,
        ecsi_update_scale_min=config.ecsi_update_scale_min,
        ecsi_update_scale_max=config.ecsi_update_scale_max,
        ecsi_update_scale_init=config.ecsi_update_scale_init,
        num_blocks=config.num_blocks,
    )


def test_best_and_last_checkpoints_are_saved_atomically(tmp_path):
    config = cfg()
    model = build_model("ecsi", config)
    optimizer, _ = make_ecsi_optimizer(model, 5e-4, 1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    history = [{"epoch": 1, "stage": "final"}]
    saved = save_ecsi_training_checkpoints(
        tmp_path,
        model,
        config,
        _training_args(config),
        optimizer,
        scaler,
        None,
        epoch=1,
        global_step=7,
        best_metric=4.88,
        history_rows=history,
        improved=True,
    )
    assert set(saved) == {"last", "best", "legacy"}
    for path in saved.values():
        payload = torch.load(path, map_location="cpu")
        assert payload["epoch"] == 1
        assert payload["global_step"] == 7
        assert payload["history_rows"] == history
        assert "optimizer_state_dict" in payload
        assert "scaler_state_dict" in payload
    assert not list(tmp_path.glob("*.tmp"))


def test_full_resume_restores_optimizer_scaler_and_epoch(tmp_path):
    config = cfg()
    model = build_model("ecsi", config)
    optimizer, _ = make_ecsi_optimizer(model, 5e-4, 1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.full_like(parameter, 1e-4)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    paths = save_ecsi_training_checkpoints(
        tmp_path,
        model,
        config,
        _training_args(config),
        optimizer,
        scaler,
        None,
        epoch=3,
        global_step=19,
        best_metric=2.5,
        history_rows=[{"epoch": 3}],
        improved=True,
    )
    payload = torch.load(paths["last"], map_location="cpu")

    restored_model = build_model("ecsi", config)
    strict_load_resume_weights(restored_model, config, payload, "ecsi")
    restored_optimizer, _ = make_ecsi_optimizer(restored_model, 5e-4, 1e-3)
    restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
    state = restore_full_training_state(
        payload, restored_optimizer, restored_scaler
    )
    assert state == {
        "start_epoch": 4,
        "global_step": 19,
        "best_metric": 2.5,
        "history_rows": [{"epoch": 3}],
    }
    assert len(restored_optimizer.state) == len(optimizer.state)


def test_weights_only_resume_is_strict(tmp_path):
    config = cfg()
    source = build_model("ecsi", config)
    checkpoint = tmp_path / "weights.pt"
    save_checkpoint(checkpoint, source, config, "ecsi")
    payload = torch.load(checkpoint, map_location="cpu")
    target = build_model("ecsi", config)
    strict_load_resume_weights(target, config, payload, "ecsi")
    for source_value, target_value in zip(
        source.state_dict().values(), target.state_dict().values()
    ):
        torch.testing.assert_close(source_value, target_value, atol=0, rtol=0)

    broken = dict(payload)
    broken["state_dict"] = dict(payload["state_dict"])
    broken["state_dict"].pop(next(iter(broken["state_dict"])))
    with pytest.raises(RuntimeError, match="missing keys"):
        strict_load_resume_weights(target, config, broken, "ecsi")


@pytest.mark.parametrize("num_workers", [0, 2])
def test_dataloader_worker_options_are_legal(num_workers):
    args = SimpleNamespace(
        num_workers=num_workers,
        prefetch_factor=4,
        batch_size=1,
        seed=3407,
        pin_memory=True,
        persistent_workers=True,
    )
    kwargs = dataloader_kwargs(args, shuffle=True)
    assert kwargs["num_workers"] == num_workers
    if num_workers == 0:
        assert "prefetch_factor" not in kwargs
        assert "persistent_workers" not in kwargs
    else:
        assert kwargs["prefetch_factor"] == 4
        assert kwargs["persistent_workers"] is True


def test_full_maps_are_only_returned_when_explicitly_requested():
    model = build_model("ecsi", cfg()).eval()
    waveform = torch.randn(1, 64)
    with torch.no_grad():
        reduced = model(waveform, return_diagnostics=True)
        exported = model(
            waveform,
            return_diagnostics=True,
            return_full_maps=True,
        )
    map_keys = {
        "error_map",
        "residual_energy",
        "entropy",
        "leakage",
        "update_map",
    }
    assert map_keys.isdisjoint(reduced["diagnostics"][0])
    assert map_keys.issubset(exported["diagnostics"][0])


def test_residual_calibrated_forward_is_finite_and_returns_losses():
    model = build_model("ecsi", cfg(update_mode="residual_calibrated")).eval()
    waveform = torch.randn(2, 64)
    with torch.no_grad():
        output = model(
            waveform,
            return_diagnostics=True,
            return_stage_waveforms=True,
            consistency_lambda=0.0,
        )
    assert output["final"].shape == (2, 2, 64)
    assert torch.isfinite(output["final"]).all()
    for key in (
        "update_budget_loss",
        "low_error_identity_loss",
        "hard_error_activation_reward",
        "hard_gate_margin_loss",
    ):
        assert torch.isfinite(output[key])


def test_basic_mode_keeps_legacy_update_path_and_zero_s33b_losses():
    implicit = ECSIBlock(8, 8).eval()
    explicit = ECSIBlock(8, 8, update_mode="basic").eval()
    explicit.load_state_dict(implicit.state_dict(), strict=True)
    assert implicit.calibrated_update is None
    assert explicit.calibrated_update is None
    mixture, states, probabilities = block_inputs(2)
    with torch.no_grad():
        expected, diagnostics = implicit(
            mixture,
            states,
            probabilities,
            return_diagnostics=True,
            consistency_lambda=0.0,
        )
        actual = explicit(
            mixture,
            states,
            probabilities,
            consistency_lambda=0.0,
        )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for key in (
        "update_budget_loss",
        "low_error_identity_loss",
        "hard_error_activation_reward",
        "hard_gate_margin_loss",
    ):
        assert float(diagnostics[key]) == 0.0


def test_residual_calibration_prefers_constructed_high_error_region():
    torch.manual_seed(13)
    module = ResidualCalibratedUpdate(8, error_groups=1, hidden_channels=8).eval()
    batch, channels, time = 2, 8, 16
    state = torch.randn(batch, channels, time)
    interaction = torch.randn_like(state)
    residual = torch.randn_like(state)
    entropy = torch.zeros(batch, 1, time)
    leakage = torch.zeros(batch, 1, time)
    error = torch.zeros(batch, 1, time)
    error[..., time // 2 :] = 1.0
    with torch.no_grad():
        delta, gate = module(
            state,
            interaction,
            error,
            residual,
            entropy,
            leakage,
            torch.tensor(0.02),
        )
    easy = slice(0, time // 2)
    hard = slice(time // 2, time)
    assert float(gate[..., hard].mean()) > float(gate[..., easy].mean())
    assert float(delta[..., hard].abs().mean()) > float(
        delta[..., easy].abs().mean()
    )


def test_residual_calibrated_empty_region_statistics_are_safe():
    value = torch.randn(2, 3, 5, requires_grad=True)
    empty = torch.zeros(2, 1, 5, dtype=torch.bool)
    loss = _masked_mean(value, empty)
    assert float(loss.detach()) == 0.0
    assert torch.isfinite(loss)
    loss.backward()
    torch.testing.assert_close(value.grad, torch.zeros_like(value))

    block = ECSIBlock(
        8,
        8,
        update_mode="residual_calibrated",
        hard_error_q=0.0,
    ).eval()
    mixture, states, probabilities = block_inputs(2)
    with torch.no_grad():
        output, diagnostics = block(
            mixture,
            states,
            probabilities,
            return_diagnostics=True,
            consistency_lambda=0.0,
        )
    assert torch.isfinite(output).all()
    assert torch.isfinite(diagnostics["update_gate_easy_mean"])
    assert torch.isfinite(diagnostics["delta_abs_easy_mean"])


def test_residual_calibrated_k2_permutation_equivariance():
    block = ECSIBlock(8, 8, update_mode="residual_calibrated").eval()
    mixture, states, probabilities = block_inputs(2)
    permutation = torch.tensor([1, 0])
    with torch.no_grad():
        expected = block(
            mixture,
            states,
            probabilities,
            consistency_lambda=0.0,
        )
        actual = block(
            mixture,
            states[:, permutation],
            probabilities[:, permutation],
            consistency_lambda=0.0,
        )
    torch.testing.assert_close(
        actual, expected[:, permutation], atol=1e-6, rtol=1e-6
    )


def test_residual_calibrated_consistency_zero_is_exact():
    model = build_model("ecsi", cfg(update_mode="residual_calibrated")).eval()
    waveform = torch.randn(1, 64)
    with torch.no_grad():
        output = model(
            waveform,
            return_diagnostics=True,
            return_stage_waveforms=True,
            consistency_lambda=0.0,
        )
    torch.testing.assert_close(
        output["after_consistency"], output["after_update"], atol=0, rtol=0
    )


def test_s33b_ablations_change_actual_conditioning_inputs():
    full = ECSIBlock(8, 8, update_mode="residual_calibrated").eval()
    no_error = ECSIBlock(
        8, 8, ablation="no_error_map", update_mode="residual_calibrated"
    ).eval()
    no_competition = ECSIBlock(
        8, 8, ablation="no_competition", update_mode="residual_calibrated"
    ).eval()
    with torch.no_grad():
        full.competition.output_projection.weight.normal_(0.0, 0.05)
        full.competition.output_projection.bias.zero_()
    no_error.load_state_dict(full.state_dict(), strict=True)
    no_competition.load_state_dict(full.state_dict(), strict=True)
    mixture, states, probabilities = block_inputs(2)
    ramp = torch.linspace(-1.0, 1.0, states.size(-1))
    states = states + ramp.view(1, 1, 1, -1)

    def maps(block):
        with torch.no_grad():
            _, diagnostics = block(
                mixture,
                states,
                probabilities,
                return_diagnostics=True,
                return_full_maps=True,
                consistency_lambda=0.0,
            )
        return diagnostics

    full_maps = maps(full)
    no_error_maps = maps(no_error)
    no_competition_maps = maps(no_competition)
    assert float(full_maps["conditioned_error_map"].std()) > 0.0
    torch.testing.assert_close(
        no_error_maps["conditioned_error_map"],
        torch.full_like(no_error_maps["conditioned_error_map"], 0.5),
        atol=0,
        rtol=0,
    )
    assert not torch.equal(
        full_maps["conditioned_error_map"],
        no_error_maps["conditioned_error_map"],
    )
    assert float(full_maps["cross_speaker_feature_map"].abs().sum()) > 0.0
    torch.testing.assert_close(
        no_competition_maps["cross_speaker_feature_map"],
        torch.zeros_like(no_competition_maps["cross_speaker_feature_map"]),
        atol=0,
        rtol=0,
    )
    assert float(no_error_maps["hard_error_fraction"]) == 0.0
    assert float(no_error_maps["update_gate_hard_mean"]) == 0.0
    assert float(no_error_maps["delta_abs_hard_mean"]) == 0.0
    assert float(no_error_maps["hard_error_activation_reward"]) == 0.0
    assert float(no_error_maps["hard_gate_margin_loss"]) == 0.0
    assert float(no_error_maps["low_error_identity_loss"]) > 0.0
    assert float(no_error_maps["update_gate_easy_mean"]) == pytest.approx(
        float(no_error_maps["update_gate_mean"]), abs=1e-7
    )
    assert float(no_error_maps["delta_abs_easy_mean"]) == pytest.approx(
        float(no_error_maps["delta_abs_mean"]), abs=1e-7
    )
    assert not bool(no_error_maps["hard_error_mask"].any())
    assert bool(no_error_maps["easy_error_mask"].all())
    assert float(full_maps["hard_error_fraction"]) == pytest.approx(
        0.25, abs=0.02
    )
    assert float(no_competition_maps["hard_error_fraction"]) == pytest.approx(
        0.25, abs=0.02
    )


def test_checkpoint_restores_s33b_update_and_hard_error_config(tmp_path):
    config = cfg(update_mode="residual_calibrated")
    config.ecsi_hard_error_q = 0.8
    config.ecsi_hard_loss_weight = 0.07
    config.ecsi_update_budget_weight = 0.012
    config.ecsi_low_error_identity_weight = 0.023
    config.ecsi_calibration_hidden = 12
    config.ecsi_hard_gate_margin = 0.06
    model = build_model("ecsi", config)
    checkpoint = tmp_path / "s33b.pt"
    save_checkpoint(checkpoint, model, config, "ecsi")
    restored, restored_config, kind = load_checkpoint(checkpoint)
    assert kind == "ecsi"
    assert restored_config.ecsi_update_mode == "residual_calibrated"
    assert restored_config.ecsi_hard_error_q == pytest.approx(0.8)
    assert restored_config.ecsi_hard_loss_weight == pytest.approx(0.07)
    assert restored_config.ecsi_update_budget_weight == pytest.approx(0.012)
    assert restored_config.ecsi_low_error_identity_weight == pytest.approx(0.023)
    assert restored_config.ecsi_calibration_hidden == 12
    assert restored_config.ecsi_hard_gate_margin == pytest.approx(0.06)
    assert restored.ecsi_block.update_mode == "residual_calibrated"


def test_s33b_mode_applies_preserving_training_defaults(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_librimix.py",
            "--librimix-root",
            "unused",
            "--model",
            "ecsi",
            "--backbone",
            "dprnn",
            "--num-blocks",
            "3",
            "--ecsi-update-mode",
            "residual_calibrated",
        ],
    )
    args = parse_args()
    assert args.batch_size == 2
    assert args.accum_steps == 2
    assert args.grad_clip_norm == pytest.approx(0.5)
    assert args.ecsi_trunk_lr == pytest.approx(0.0)
    assert args.ecsi_lr == pytest.approx(1e-4)
    assert args.ecsi_final_consistency_lambda == pytest.approx(0.0)
    assert args.ecsi_update_scale_min == pytest.approx(0.001)
    assert args.ecsi_update_scale_max == pytest.approx(0.08)
    assert args.ecsi_update_scale_init == pytest.approx(0.02)
    assert args.ecsi_freeze_trunk_epochs == args.epochs


def test_b4_partial_initialization_is_checked_and_exact(tmp_path):
    b4_config = cfg()
    b4_config.model_kind = "baseline"
    b4_config.num_blocks = 4
    torch.manual_seed(23)
    b4 = build_model("baseline", b4_config)
    checkpoint = tmp_path / "b4.pt"
    save_checkpoint(checkpoint, b4, b4_config, "baseline")

    torch.manual_seed(29)
    ecsi = build_model("ecsi", cfg())
    ecsi_before = {
        key: value.clone()
        for key, value in ecsi.state_dict().items()
        if key.startswith("ecsi_block.")
    }
    report = load_b4_into_ecsi(ecsi, checkpoint)
    source = b4.state_dict()
    target = ecsi.state_dict()

    for key, value in target.items():
        if key.startswith("ecsi_block."):
            torch.testing.assert_close(value, ecsi_before[key], atol=0, rtol=0)
        else:
            torch.testing.assert_close(value, source[key], atol=0, rtol=0)
    assert report["intentionally_skipped_keys"]
    assert all(
        key.startswith("separator.blocks.3.")
        for key in report["intentionally_skipped_keys"]
    )


def test_legacy_models_still_forward():
    base = cfg(); base.num_blocks = 4; base.model_kind = "baseline"
    sti = cfg(); sti.num_blocks = 4; sti.sti_num_repeats = 2; sti.model_kind = "sti"
    ec = cfg(); ec.num_blocks = 4; ec.sti_num_repeats = 2; ec.model_kind = "ec_sti"
    for kind, config in (("baseline", base), ("sti", sti), ("ec_sti", ec)):
        output = build_model(kind, config).eval()(torch.randn(1, 64))
        assert output.shape == (1, 2, 64)
