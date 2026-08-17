import csv
import subprocess
import sys
from pathlib import Path

import torch

import evaluate_librimix
from common import build_model, save_checkpoint
from srssn import ModelConfig


class TinyLibriMixDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root,
        sample_rate=8000,
        mode="min",
        subset="test",
        mix_type="mix_clean",
        num_speakers=2,
        segment_seconds=1.0,
        random_crop=False,
    ):
        self.items = [
            Path(root) / "wav8k" / mode / subset / mix_type / f"utt_{idx}.wav"
            for idx in range(2)
        ]
        self.source_dirs = [
            Path(root) / "wav8k" / mode / subset / f"s{idx}"
            for idx in range(1, num_speakers + 1)
        ]
        self.sample_rate = sample_rate
        self.num_speakers = num_speakers
        self.length = 64

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        generator = torch.Generator().manual_seed(1000 + idx)
        target = torch.randn(self.num_speakers, self.length, generator=generator)
        mixture = target.sum(dim=0)
        return mixture, target


def tiny_baseline_config():
    return ModelConfig(
        model_kind="baseline",
        num_speakers=2,
        backbone="dprnn",
        coarse_channels=8,
        coarse_kernel_size=4,
        coarse_stride=2,
        bottleneck_channels=4,
        hidden_channels=4,
        chunk_size=4,
        num_blocks=1,
        nhead=1,
        seed=3407,
    )


def test_export_utterance_metrics_matches_summary(tmp_path, monkeypatch):
    config = tiny_baseline_config()
    model = build_model("baseline", config)
    checkpoint = tmp_path / "tiny_baseline.pt"
    save_checkpoint(checkpoint, model, config, "baseline")
    export_dir = tmp_path / "eval"
    monkeypatch.setattr(evaluate_librimix, "LibriMixDataset", TinyLibriMixDataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_librimix.py",
            "--checkpoint",
            str(checkpoint),
            "--librimix-root",
            str(tmp_path / "librimix"),
            "--device",
            "cpu",
            "--sample-rate",
            "8000",
            "--segment-seconds",
            "1.0",
            "--max-batches",
            "2",
            "--benchmark-batches",
            "0",
            "--warmup-batches",
            "0",
            "--export-dir",
            str(export_dir),
            "--export-count",
            "0",
            "--export-utterance-metrics",
        ],
    )

    evaluate_librimix.main()

    utterance_csv = export_dir / "utterance_metrics.csv"
    summary_csv = export_dir / "metrics_summary.csv"
    assert utterance_csv.exists()
    assert summary_csv.exists()

    with utterance_csv.open("r", newline="", encoding="utf-8") as handle:
        utterance_rows = list(csv.DictReader(handle))
    assert utterance_rows
    for column in ["utt_id", "stage", "SI-SNRi", "SI-SDRi"]:
        assert column in utterance_rows[0]

    final_values = [
        float(row["SI-SNRi"]) for row in utterance_rows if row["stage"] == "final"
    ]
    assert len(final_values) == 2
    utterance_mean = sum(final_values) / len(final_values)

    with summary_csv.open("r", newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    final_summary = next(row for row in summary_rows if row["stage"] == "final")
    assert abs(utterance_mean - float(final_summary["SI-SNRi"])) < 1e-5


def test_paired_s39_significance_tool_outputs_summary(tmp_path):
    baseline_csv = tmp_path / "baseline.csv"
    proposed_csv = tmp_path / "proposed.csv"
    fieldnames = ["utt_id", "stage", "SI-SNRi", "SI-SDRi"]
    baseline_rows = [
        {"utt_id": "utt_a", "stage": "final", "SI-SNRi": "10.0", "SI-SDRi": "10.0"},
        {"utt_id": "utt_b", "stage": "final", "SI-SNRi": "12.0", "SI-SDRi": "12.0"},
        {"utt_id": "utt_c", "stage": "final", "SI-SNRi": "8.0", "SI-SDRi": "8.0"},
    ]
    proposed_rows = [
        {"utt_id": "utt_a", "stage": "final", "SI-SNRi": "10.2", "SI-SDRi": "10.2"},
        {"utt_id": "utt_b", "stage": "final", "SI-SNRi": "12.1", "SI-SDRi": "12.1"},
        {"utt_id": "utt_c", "stage": "final", "SI-SNRi": "7.9", "SI-SDRi": "7.9"},
    ]
    for path, rows in [(baseline_csv, baseline_rows), (proposed_csv, proposed_rows)]:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    out_dir = tmp_path / "paired"
    result = subprocess.run(
        [
            sys.executable,
            str(Path("tools") / "paired_s39_significance.py"),
            "--baseline-csv",
            str(baseline_csv),
            "--proposed-csv",
            str(proposed_csv),
            "--baseline-name",
            "V2-SRSSN",
            "--proposed-name",
            "S39-V2-ECSI",
            "--stage",
            "final",
            "--metric",
            "SI-SNRi",
            "--n-bootstrap",
            "100",
            "--seed",
            "1234",
            "--out-dir",
            str(out_dir),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "number of paired utterances: 3" in result.stdout
    assert (out_dir / "paired_utterance_gains.csv").exists()
    assert (out_dir / "paired_significance_summary.csv").exists()
    assert (out_dir / "paired_significance_summary.md").exists()
    assert (out_dir / "paired_gain_by_quartile.csv").exists()
