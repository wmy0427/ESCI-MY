"""Re-run the predefined WHAM-noisy qualitative cases and export full ECSI maps."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def _install_typing_extensions_shim(path: str | None) -> None:
    if not path:
        return
    spec = importlib.util.spec_from_file_location("typing_extensions", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load typing_extensions from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["typing_extensions"] = module
    spec.loader.exec_module(module)


def _read_wav(path: Path):
    from scipy.io import wavfile

    sample_rate, audio = wavfile.read(path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = float(max(abs(info.min), info.max))
        audio = audio.astype(np.float32) / scale
    else:
        audio = audio.astype(np.float32)
    return int(sample_rate), audio


def _write_wav(path: Path, sample_rate: int, audio: np.ndarray) -> None:
    from scipy.io import wavfile

    wavfile.write(path, sample_rate, np.asarray(audio, dtype=np.float32))


def _si_snr(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-8) -> float:
    reference = reference.astype(np.float64) - np.mean(reference)
    estimate = estimate.astype(np.float64) - np.mean(estimate)
    scale = np.dot(estimate, reference) / (np.dot(reference, reference) + eps)
    target = scale * reference
    noise = estimate - target
    return float(10.0 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps)))


def _align_and_score(mixture: np.ndarray, references: np.ndarray, estimates: np.ndarray):
    permutations = ((0, 1), (1, 0))
    scores = []
    for permutation in permutations:
        aligned = estimates[list(permutation)]
        scores.append(np.mean([_si_snr(references[i], aligned[i]) for i in range(2)]))
    best_index = int(np.argmax(scores))
    best_permutation = permutations[best_index]
    aligned = estimates[list(best_permutation)]
    mixture_score = np.mean([_si_snr(references[i], mixture) for i in range(2)])
    sisnri = float(scores[best_index] - mixture_score)
    return aligned, best_permutation, sisnri


def _map_to_numpy(diagnostics: dict, key: str, reduction: str) -> np.ndarray:
    value = diagnostics[key].detach().float().cpu().numpy()
    if value.ndim == 4:
        value = value[0]
    if value.ndim != 3:
        raise ValueError(f"Unexpected {key} shape: {value.shape}")
    if reduction == "rms":
        return np.sqrt(np.mean(value * value, axis=1) + 1e-12)
    if reduction == "abs_mean":
        return np.mean(np.abs(value), axis=1)
    return np.mean(value, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-root", type=Path, required=True)
    parser.add_argument("--v2-checkpoint", type=Path, required=True)
    parser.add_argument("--s39c-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--typing-extensions-shim")
    args = parser.parse_args()

    _install_typing_extensions_shim(args.typing_extensions_shim)
    import torch

    from common import load_checkpoint

    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.selection_root / "selected_cases_all.csv").open(newline="", encoding="utf-8-sig") as handle:
        cases = list(csv.DictReader(handle))

    print("Loading V2 checkpoint...", flush=True)
    v2_model, v2_config, v2_kind = load_checkpoint(args.v2_checkpoint, map_location="cpu")
    print("Loading S39-C checkpoint...", flush=True)
    s39c_model, s39c_config, s39c_kind = load_checkpoint(args.s39c_checkpoint, map_location="cpu")
    v2_model.eval()
    s39c_model.eval()

    rows = []
    for index, case in enumerate(cases, start=1):
        label = case["case_label"]
        utt_key = str(int(float(case["utt_key"])))
        source_dirs = list((args.selection_root / "selected_case_audio_inputs").glob(f"{label}_utt{utt_key}_*"))
        if len(source_dirs) != 1:
            raise FileNotFoundError(f"Expected one source directory for {label}/{utt_key}, found {source_dirs}")
        source_dir = source_dirs[0]
        sample_rate, mixture = _read_wav(source_dir / "mix_both.wav")
        sr1, ref1 = _read_wav(source_dir / "ref_s1.wav")
        sr2, ref2 = _read_wav(source_dir / "ref_s2.wav")
        if not (sample_rate == sr1 == sr2 == 8000):
            raise ValueError(f"Unexpected sample rate for {utt_key}: {sample_rate}, {sr1}, {sr2}")
        length = min(len(mixture), len(ref1), len(ref2))
        mixture = mixture[:length]
        references = np.stack([ref1[:length], ref2[:length]])
        tensor = torch.from_numpy(mixture).unsqueeze(0)

        print(f"[{index}/{len(cases)}] Inference {label}, utt {utt_key}, {length / sample_rate:.2f} s", flush=True)
        with torch.inference_mode():
            v2_estimates = v2_model(tensor).squeeze(0).float().cpu().numpy()[..., :length]
            s39c_result = s39c_model(
                tensor,
                return_diagnostics=True,
                return_full_maps=True,
            )
        s39c_estimates = s39c_result["final"].squeeze(0).float().cpu().numpy()[..., :length]
        diagnostics = s39c_result["diagnostics"]
        if diagnostics is None or "cross_speaker_feature_map" not in diagnostics:
            raise RuntimeError("S39-C did not return cross_speaker_feature_map")

        v2_aligned, v2_permutation, v2_sisnri = _align_and_score(mixture, references, v2_estimates)
        s39c_aligned, s39c_permutation, s39c_sisnri = _align_and_score(mixture, references, s39c_estimates)

        case_dir = args.output_root / f"{label}_utt{utt_key}"
        case_dir.mkdir(parents=True, exist_ok=True)
        _write_wav(case_dir / "mix_both.wav", sample_rate, mixture)
        _write_wav(case_dir / "ref_s1.wav", sample_rate, references[0])
        _write_wav(case_dir / "ref_s2.wav", sample_rate, references[1])
        for speaker in range(2):
            _write_wav(case_dir / f"v2_out_s{speaker + 1}.wav", sample_rate, v2_aligned[speaker])
            _write_wav(case_dir / f"s39c_out_s{speaker + 1}.wav", sample_rate, s39c_aligned[speaker])

        np.savez_compressed(
            case_dir / "s39c_competition_maps.npz",
            cross_speaker_feature_rms=_map_to_numpy(diagnostics, "cross_speaker_feature_map", "rms"),
            update_gate_mean=_map_to_numpy(diagnostics, "update_gate_map", "mean"),
            update_abs_mean=_map_to_numpy(diagnostics, "update_map", "abs_mean"),
            error_mean=_map_to_numpy(diagnostics, "error_map", "mean"),
            hard_error_fraction=np.mean(
                diagnostics["hard_error_mask"].detach().float().cpu().numpy()[0], axis=1
            ),
        )
        measured_gain = s39c_sisnri - v2_sisnri
        metadata = {
            "case_label": label,
            "utt_key": utt_key,
            "sample_rate": sample_rate,
            "num_samples": length,
            "duration_s": length / sample_rate,
            "reported_v2_sisnri_db": float(case["v2"]),
            "reported_s39c_sisnri_db": float(case["s39c"]),
            "reported_gain_db": float(case["gain"]),
            "measured_v2_sisnri_db": v2_sisnri,
            "measured_s39c_sisnri_db": s39c_sisnri,
            "measured_gain_db": measured_gain,
            "v2_permutation": list(v2_permutation),
            "s39c_permutation": list(s39c_permutation),
        }
        (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        rows.append(metadata)
        print(
            f"  measured V2={v2_sisnri:.4f}, S39-C={s39c_sisnri:.4f}, gain={measured_gain:+.4f} dB",
            flush=True,
        )

    with (args.output_root / "inference_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "v2_checkpoint": str(args.v2_checkpoint),
        "s39c_checkpoint": str(args.s39c_checkpoint),
        "v2_kind": v2_kind,
        "s39c_kind": s39c_kind,
        "v2_config": vars(v2_config),
        "s39c_config": vars(s39c_config),
    }
    (args.output_root / "checkpoint_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved outputs to {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
