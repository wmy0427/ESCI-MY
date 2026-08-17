import csv
import math
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - optional runtime dependency
    sf = None


def load_audio_mono(path):
    """Load audio as a float mono tensor without relying on torchcodec.

    Recent torchaudio versions may route WAV loading through torchcodec. Some
    cloud images have torchcodec/ffmpeg/CUDA runtime mismatches, so we keep
    this path on soundfile/scipy instead.
    """
    path = str(path)
    if sf is not None:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data).mean(dim=1)
        return wav, sr

    from scipy.io import wavfile
    sr, data = wavfile.read(path)
    wav = torch.as_tensor(data)
    if wav.ndim > 1:
        wav = wav.float().mean(dim=1)
    else:
        wav = wav.float()
    if data.dtype.kind in {"i", "u"}:
        max_abs = float(max(abs(torch.iinfo(torch.as_tensor(data).dtype).min), torch.iinfo(torch.as_tensor(data).dtype).max))
        wav = wav / max_abs
    return wav, sr


def resample_audio(wav: torch.Tensor, source_rate: int, target_rate: int):
    if source_rate == target_rate:
        return wav
    try:
        from math import gcd

        from scipy.signal import resample_poly

        divisor = gcd(source_rate, target_rate)
        up = target_rate // divisor
        down = source_rate // divisor
        data = resample_poly(wav.detach().cpu().numpy(), up, down).copy()
        return torch.from_numpy(data).float()
    except Exception:
        new_len = max(1, round(wav.numel() * target_rate / source_rate))
        return torch.nn.functional.interpolate(
            wav.float().view(1, 1, -1),
            size=new_len,
            mode="linear",
            align_corners=False,
        ).view(-1)


class ToySineMixtureDataset(Dataset):
    """Small deterministic-ish two-speaker toy set for smoke testing."""

    def __init__(self, length=128, sample_rate=8000, seconds=0.25, num_speakers=2):
        self.length = length
        self.sample_rate = sample_rate
        self.samples = int(sample_rate * seconds)
        self.num_speakers = num_speakers

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        gen = torch.Generator().manual_seed(idx)
        t = torch.arange(self.samples, dtype=torch.float32) / self.sample_rate
        sources = []
        base_freqs = torch.linspace(180.0, 620.0, self.num_speakers)
        for spk in range(self.num_speakers):
            freq = base_freqs[spk] + torch.randint(0, 80, (1,), generator=gen).float()
            phase = torch.rand(1, generator=gen) * 2 * math.pi
            amp = 0.35 + 0.25 * torch.rand(1, generator=gen)
            wav = amp * torch.sin(2 * math.pi * freq * t + phase)
            wav += 0.1 * amp * torch.sin(2 * math.pi * (freq * 2.01) * t + phase)
            sources.append(wav)
        sources = torch.stack(sources, dim=0)
        mixture = sources.sum(dim=0)
        mixture = mixture / mixture.abs().max().clamp_min(1e-6) * 0.8
        sources = sources / sources.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) * 0.5
        return mixture, sources


class CsvMixtureDataset(Dataset):
    """CSV dataset with columns mixture, source1, source2, ..."""

    def __init__(self, csv_path, sample_rate=8000, segment_seconds=2.0):
        self.csv_path = Path(csv_path)
        self.root = self.csv_path.parent
        self.sample_rate = sample_rate
        self.segment_len = int(sample_rate * segment_seconds)
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise ValueError("CSV is empty")
        self.source_cols = sorted(k for k in self.rows[0] if k.startswith("source"))
        if "mixture" not in self.rows[0] or not self.source_cols:
            raise ValueError("CSV needs mixture and source* columns")

    def __len__(self):
        return len(self.rows)

    def _resolve(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def _load_mono(self, value):
        wav, sr = load_audio_mono(self._resolve(value))
        if sr != self.sample_rate:
            wav = resample_audio(wav, sr, self.sample_rate)
        return wav

    def _crop_or_pad(self, wav, start):
        if wav.numel() < self.segment_len:
            return torch.nn.functional.pad(wav, (0, self.segment_len - wav.numel()))
        return wav[start : start + self.segment_len]

    def __getitem__(self, idx):
        row = self.rows[idx]
        mixture = self._load_mono(row["mixture"])
        max_start = max(0, mixture.numel() - self.segment_len)
        start = random.randint(0, max_start) if max_start else 0
        mixture = self._crop_or_pad(mixture, start)
        sources = [self._crop_or_pad(self._load_mono(row[c]), start) for c in self.source_cols]
        return mixture, torch.stack(sources, dim=0)


class LibriMixDataset(Dataset):
    """Read LibriMix from the official wav directory layout.

    Expected examples:
    - Libri2Mix/wav8k/min/train-100/mix_clean/*.wav
    - Libri2Mix/wav8k/min/dev/mix_clean/*.wav
    - Libri2Mix/wav8k/max/test/mix_both/*.wav

    The source folders are `s1`, `s2`, and optionally `s3`.
    """

    def __init__(
        self,
        root,
        sample_rate=8000,
        mode="min",
        subset="train-100",
        mix_type="mix_clean",
        num_speakers=2,
        segment_seconds=2.0,
        random_crop=True,
    ):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.mode = mode
        self.subset = subset
        self.mix_type = mix_type
        self.num_speakers = num_speakers
        self.segment_len = None if segment_seconds is None or segment_seconds <= 0 else int(sample_rate * segment_seconds)
        self.random_crop = random_crop

        wav_dir_name = f"wav{sample_rate // 1000}k"
        self.base = self._find_base(wav_dir_name)
        self.metadata = self._load_metadata()
        if mix_type == "mix_clean" and not (self.base / mix_type).exists() and (self.base / "mix_single").exists():
            mix_type = "mix_single"
        self.mix_dir = self.base / mix_type
        if not self.mix_dir.exists():
            raise FileNotFoundError(f"LibriMix mixture folder not found: {self.mix_dir}")

        self.source_dirs = [self.base / f"s{i}" for i in range(1, num_speakers + 1)]
        missing = [str(path) for path in self.source_dirs if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing LibriMix source folders: " + ", ".join(missing))

        if self.metadata:
            self.items = self.metadata
        else:
            self.items = sorted(self.mix_dir.glob("*.wav"))
        if not self.items:
            raise FileNotFoundError(f"No wav files found in {self.mix_dir}")

    def _find_base(self, wav_dir_name):
        aliases = {
            "train-100": "train-clean-100",
            "train": "train-clean-100",
            "dev": "dev-clean",
            "valid": "dev-clean",
            "validation": "dev-clean",
            "test": "test-clean",
        }
        split_names = [self.subset]
        alias = aliases.get(self.subset)
        if alias and alias not in split_names:
            split_names.append(alias)
        candidates = [
            self.root / wav_dir_name / self.mode / self.subset,
            self.root / f"Libri{self.num_speakers}Mix" / wav_dir_name / self.mode / self.subset,
        ]
        for split_name in split_names:
            candidates.extend(
                [
                    self.root / split_name,
                    self.root / "LM2Mix" / split_name,
                    self.root / f"Libri{self.num_speakers}Mix" / split_name,
                ]
            )
        for candidate in candidates:
            if candidate.exists():
                return candidate
        matches = list(self.root.rglob(f"{wav_dir_name}/{self.mode}/{self.subset}"))
        for split_name in split_names:
            matches.extend(self.root.rglob(split_name))
        if matches:
            return matches[0]
        raise FileNotFoundError(
            "Could not find LibriMix split. Expected something like "
            f"Libri{self.num_speakers}Mix/{wav_dir_name}/{self.mode}/{self.subset} "
            "or LM2Mix/train-clean-100"
        )

    def _load_metadata(self):
        metadata_path = self.base / "metadata.csv"
        if not metadata_path.exists():
            return []
        rows = []
        with metadata_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mix_value = row.get("mixture_path") or row.get("mixture") or row.get("mix")
                if not mix_value:
                    continue
                sources = []
                for i in range(1, self.num_speakers + 1):
                    value = row.get(f"s{i}_path") or row.get(f"source{i}") or row.get(f"s{i}")
                    if not value:
                        break
                    sources.append(Path(value))
                if len(sources) == self.num_speakers:
                    rows.append((Path(mix_value), sources))
        return rows

    def __len__(self):
        return len(self.items)

    def _load_mono(self, path):
        wav, sr = load_audio_mono(path)
        if sr != self.sample_rate:
            wav = resample_audio(wav, sr, self.sample_rate)
        return wav

    def _crop_or_pad(self, wav, start):
        if self.segment_len is None:
            return wav
        if wav.numel() < self.segment_len:
            return torch.nn.functional.pad(wav, (0, self.segment_len - wav.numel()))
        return wav[start : start + self.segment_len]

    def __getitem__(self, idx):
        item = self.items[idx]
        if isinstance(item, tuple):
            mix_path, source_paths = item
        else:
            mix_path = item
            source_paths = [source_dir / mix_path.name for source_dir in self.source_dirs]
        mixture = self._load_mono(mix_path)
        if self.segment_len is None:
            start = 0
        else:
            max_start = max(0, mixture.numel() - self.segment_len)
            start = random.randint(0, max_start) if self.random_crop and max_start else 0
        mixture = self._crop_or_pad(mixture, start)
        sources = []
        for source_path in source_paths:
            sources.append(self._crop_or_pad(self._load_mono(source_path), start))
        return mixture, torch.stack(sources, dim=0)
