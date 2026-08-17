import csv
import math
import sys

import torch

from evaluate_librimix import (
    CORE_METRIC_KEYS,
    CORE_SUMMARY_COLUMNS,
    EXTENDED_METRIC_KEYS,
    get_summary_columns,
    parse_args,
    summary_markdown_table,
    write_metrics_csv,
)
from srssn.metrics import evaluate_batch, full_markdown_table


def summary_row(**metrics):
    row = {
        "model": "toy",
        "profile": "",
        "seed": "",
        "unique_dprnn_blocks": "",
        "total_dprnn_executions": "",
        "stage": "final",
        "ParamsM": 1.0,
        "PeakMemMiB": 0.0,
        "InferMs": 2.0,
        "InferP50Ms": 2.0,
        "InferP90Ms": 2.0,
    }
    row.update(metrics)
    return row


def test_core_metric_set_hides_non_main_metrics(tmp_path):
    row = summary_row(
        **{
            "SI-SNRi": 12.345678,
            "SI-SDRi": 12.123456,
            "SNRi": -79.0,
            "SDRi": -79.0,
            "SSNRi": -11.0,
            "STOI": float("nan"),
            "PESQ": float("nan"),
        }
    )
    table = full_markdown_table([row], metric_keys=CORE_METRIC_KEYS)
    assert "SI-SNRi" in table
    assert "SI-SDRi" in table
    for hidden in ["SNRi", "SDRi", "SSNRi", "STOI", "STOIi", "PESQ", "PESQi"]:
        assert hidden not in table

    csv_path = tmp_path / "metrics_summary.csv"
    write_metrics_csv(csv_path, [row], metric_keys=CORE_METRIC_KEYS)
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        assert "SI-SNRi" in reader.fieldnames
        assert "SI-SDRi" in reader.fieldnames
        for hidden in ["SNRi", "SDRi", "SSNRi", "STOI", "STOIi", "PESQ", "PESQi"]:
            assert hidden not in reader.fieldnames
        output = next(reader)
    assert float(output["SI-SNRi"]) == row["SI-SNRi"]
    assert float(output["SI-SDRi"]) == row["SI-SDRi"]
    assert reader.fieldnames == CORE_SUMMARY_COLUMNS

    summary_table = summary_markdown_table([row], "core")
    assert summary_table.splitlines()[0] == (
        "| Model | Stage | SI-SNRi | SI-SDRi | ParamsM | PeakMemMiB | "
        "InferMs | InferP50Ms | InferP90Ms |"
    )


def test_metric_set_defaults_to_extended(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_librimix.py", "--checkpoint", "model.pt", "--librimix-root", "data"],
    )
    assert parse_args().metric_set == "extended"
    assert get_summary_columns("core") == CORE_SUMMARY_COLUMNS


def test_extended_stoi_pesq_uncomputed_are_na_or_empty_not_nan(tmp_path):
    row = summary_row(
        **{
            "SI-SNRi": 1.0,
            "SI-SDRi": 1.0,
            "SNRi": 1.0,
            "SDRi": float("nan"),
            "SSNRi": 1.0,
            "STOI": float("nan"),
            "STOIi": float("nan"),
            "PESQ": float("nan"),
            "PESQi": float("nan"),
        }
    )
    table = full_markdown_table([row], metric_keys=EXTENDED_METRIC_KEYS)
    assert "N/A" in table
    assert "nan" not in table.lower()

    csv_path = tmp_path / "metrics_summary.csv"
    write_metrics_csv(csv_path, [row], metric_keys=EXTENDED_METRIC_KEYS)
    text = csv_path.read_text(encoding="utf-8")
    assert "nan" not in text.lower()
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        output = next(csv.DictReader(handle))
    assert output["STOI"] == ""
    assert output["PESQ"] == ""
    assert output["SDRi"] == ""


def test_snri_uses_pit_permutation_and_mixture_baseline():
    torch.manual_seed(3407)
    source1 = torch.sin(torch.linspace(0, 3.14, 320))
    source2 = torch.cos(torch.linspace(0, 6.28, 320)) * 0.5
    target = torch.stack([source1, source2], dim=0).unsqueeze(0)
    mixture = target.sum(dim=1)

    perfect_swapped = target[:, [1, 0], :]
    perfect_metrics, perfect_perm = evaluate_batch(
        mixture,
        perfect_swapped,
        target,
        return_permutation=True,
    )
    mixture_repeat = mixture.unsqueeze(1).expand_as(target)
    mixture_metrics, mixture_perm = evaluate_batch(
        mixture,
        mixture_repeat,
        target,
        return_permutation=True,
    )

    assert perfect_perm[0] == (1, 0)
    assert mixture_perm
    assert perfect_metrics["SNRi"] > 20.0
    assert abs(mixture_metrics["SNRi"]) < 1e-5


def test_sdri_is_unavailable_without_reliable_bss_eval():
    torch.manual_seed(3407)
    target = torch.randn(1, 2, 320)
    mixture = target.sum(dim=1)
    metrics = evaluate_batch(mixture, target, target)
    assert math.isnan(metrics["SDRi"])
    table = full_markdown_table(
        [summary_row(**metrics)],
        metric_keys=EXTENDED_METRIC_KEYS,
    )
    assert "N/A" in table
