from pathlib import Path

import numpy as np
import torch


def limit_peak(wav: torch.Tensor, peak: float = 0.95):
    """Remove NaNs and peak-limit audio without changing quiet signals."""
    wav = torch.nan_to_num(wav.detach().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
    max_abs = wav.abs().max().clamp_min(1e-8)
    if max_abs > peak:
        wav = wav / max_abs * peak
    return wav.clamp(-peak, peak)


def safe_save_wav(path, wav: torch.Tensor, sample_rate: int = 8000, peak: float = 0.95):
    """Save a mono or multi-channel WAV with clipping protection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = limit_peak(wav, peak=peak)
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    wav_np = wav.transpose(0, 1).contiguous().numpy()
    try:
        import soundfile as sf

        sf.write(str(path), wav_np, sample_rate, subtype="PCM_16")
    except Exception:
        from scipy.io import wavfile

        wav_int16 = np.clip(wav_np, -1.0, 1.0)
        wav_int16 = (wav_int16 * 32767.0).astype(np.int16)
        wavfile.write(str(path), sample_rate, wav_int16)
