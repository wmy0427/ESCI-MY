import argparse
import csv
import math
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paired per-utterance significance analysis for S39."
    )
    parser.add_argument("--baseline-csv", required=True)
    parser.add_argument("--proposed-csv", required=True)
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--proposed-name", default="proposed")
    parser.add_argument("--stage", default="final")
    parser.add_argument("--metric", default="SI-SNRi")
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def read_stage_metrics(path, stage, metric):
    values = {}
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(line for line in handle if line.strip())
        for row in reader:
            if row.get("stage") != stage:
                continue
            utt_id = row.get("utt_id") or row.get("sample_index")
            if not utt_id:
                continue
            try:
                values[utt_id] = float(row[metric])
            except (KeyError, TypeError, ValueError):
                continue
    return values


def write_csv(path, rows, fieldnames):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values, n_bootstrap, seed):
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_bootstrap), dtype=np.float64)
    for index in range(int(n_bootstrap)):
        sample = rng.choice(values, size=values.size, replace=True)
        means[index] = sample.mean()
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def exact_two_sided_sign_pvalue(wins, losses):
    n = wins + losses
    if n == 0:
        return float("nan"), "none"
    tail = min(wins, losses)
    if n > 200:
        mean = n * 0.5
        std = math.sqrt(n * 0.25)
        z = (tail + 0.5 - mean) / std
        one_sided = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        return min(1.0, 2.0 * one_sided), "normal_approx"
    probability = 0.0
    for k in range(tail + 1):
        probability += math.comb(n, k) * (0.5 ** n)
    return min(1.0, 2.0 * probability), "exact_binomial"


def quartile_rows(paired):
    ordered = sorted(paired, key=lambda row: row["baseline_metric"])
    groups = np.array_split(np.array(ordered, dtype=object), 4)
    rows = []
    for index, group in enumerate(groups, start=1):
        group_rows = list(group)
        gains = np.array([row["gain"] for row in group_rows], dtype=np.float64)
        rows.append(
            {
                "quartile": f"Q{index}",
                "count": len(group_rows),
                "baseline_min": min((row["baseline_metric"] for row in group_rows), default=float("nan")),
                "baseline_max": max((row["baseline_metric"] for row in group_rows), default=float("nan")),
                "mean_gain": float(gains.mean()) if gains.size else float("nan"),
                "win_rate": float((gains > 0).mean()) if gains.size else float("nan"),
            }
        )
    return rows


def format_summary_markdown(summary, quartiles):
    lines = [
        "# Paired Significance Summary",
        "",
        f"- Baseline: {summary['baseline_name']}",
        f"- Proposed: {summary['proposed_name']}",
        f"- Stage: {summary['stage']}",
        f"- Metric: {summary['metric']}",
        f"- Paired utterances: {summary['paired_utterances']}",
        f"- Baseline mean: {summary['baseline_mean']:.6f}",
        f"- Proposed mean: {summary['proposed_mean']:.6f}",
        f"- Mean gain: {summary['mean_gain']:.6f}",
        f"- Median gain: {summary['median_gain']:.6f}",
        f"- Std gain: {summary['std_gain']:.6f}",
        f"- Bootstrap 95% CI: [{summary['bootstrap_ci_low']:.6f}, {summary['bootstrap_ci_high']:.6f}]",
        f"- Win rate: {summary['win_rate']:.6f}",
        f"- Loss rate: {summary['loss_rate']:.6f}",
        f"- Tie rate: {summary['tie_rate']:.6f}",
        f"- Sign-test p-value: {summary['sign_test_p_value']:.6g} ({summary['sign_test_method']})",
        "",
        "| Quartile | Count | Mean Gain | Win Rate | Baseline Range |",
        "|---|---:|---:|---:|---|",
    ]
    for row in quartiles:
        lines.append(
            f"| {row['quartile']} | {row['count']} | {row['mean_gain']:.6f} | "
            f"{row['win_rate']:.6f} | {row['baseline_min']:.6f}..{row['baseline_max']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    baseline = read_stage_metrics(args.baseline_csv, args.stage, args.metric)
    proposed = read_stage_metrics(args.proposed_csv, args.stage, args.metric)
    common_ids = sorted(set(baseline) & set(proposed))
    paired = []
    for utt_id in common_ids:
        base_value = baseline[utt_id]
        prop_value = proposed[utt_id]
        paired.append(
            {
                "utt_id": utt_id,
                "baseline_metric": base_value,
                "proposed_metric": prop_value,
                "gain": prop_value - base_value,
                "baseline_stage": args.stage,
                "proposed_stage": args.stage,
            }
        )
    if not paired:
        raise RuntimeError("No paired utterances found")

    gains = np.array([row["gain"] for row in paired], dtype=np.float64)
    baseline_values = np.array([row["baseline_metric"] for row in paired], dtype=np.float64)
    proposed_values = np.array([row["proposed_metric"] for row in paired], dtype=np.float64)
    ci_low, ci_high = bootstrap_ci(gains, args.n_bootstrap, args.seed)
    ties = np.abs(gains) <= 1e-8
    wins = gains > 1e-8
    losses = gains < -1e-8
    p_value, p_method = exact_two_sided_sign_pvalue(int(wins.sum()), int(losses.sum()))
    summary = {
        "baseline_name": args.baseline_name,
        "proposed_name": args.proposed_name,
        "stage": args.stage,
        "metric": args.metric,
        "paired_utterances": len(paired),
        "baseline_mean": float(baseline_values.mean()),
        "proposed_mean": float(proposed_values.mean()),
        "mean_gain": float(gains.mean()),
        "median_gain": float(np.median(gains)),
        "std_gain": float(gains.std(ddof=1)) if gains.size > 1 else 0.0,
        "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high),
        "win_rate": float(wins.mean()),
        "loss_rate": float(losses.mean()),
        "tie_rate": float(ties.mean()),
        "sign_test_p_value": float(p_value),
        "sign_test_method": p_method,
    }
    quartiles = quartile_rows(paired)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        out_dir / "paired_utterance_gains.csv",
        paired,
        [
            "utt_id",
            "baseline_metric",
            "proposed_metric",
            "gain",
            "baseline_stage",
            "proposed_stage",
        ],
    )
    write_csv(
        out_dir / "paired_significance_summary.csv",
        [summary],
        list(summary.keys()),
    )
    write_csv(
        out_dir / "paired_gain_by_quartile.csv",
        quartiles,
        ["quartile", "count", "baseline_min", "baseline_max", "mean_gain", "win_rate"],
    )
    (out_dir / "paired_significance_summary.md").write_text(
        format_summary_markdown(summary, quartiles),
        encoding="utf-8",
    )

    print(f"number of paired utterances: {summary['paired_utterances']}")
    print(f"baseline mean: {summary['baseline_mean']:.6f}")
    print(f"proposed mean: {summary['proposed_mean']:.6f}")
    print(f"mean gain: {summary['mean_gain']:.6f}")
    print(f"median gain: {summary['median_gain']:.6f}")
    print(f"std gain: {summary['std_gain']:.6f}")
    print(
        "bootstrap 95% CI: "
        f"[{summary['bootstrap_ci_low']:.6f}, {summary['bootstrap_ci_high']:.6f}]"
    )
    print(f"win rate: {summary['win_rate']:.6f}")
    print(f"loss rate: {summary['loss_rate']:.6f}")
    print(f"tie rate: {summary['tie_rate']:.6f}")
    print(
        "sign-test p-value: "
        f"{summary['sign_test_p_value']:.6g} ({summary['sign_test_method']})"
    )
    print("hard/easy quartile analysis:")
    for row in quartiles:
        print(
            f"{row['quartile']}: count={row['count']} "
            f"mean_gain={row['mean_gain']:.6f} win_rate={row['win_rate']:.6f}"
        )


if __name__ == "__main__":
    main()
