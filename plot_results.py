#!/usr/bin/env python3
"""Optionally plot knowledge-conditioned resistance and control overcorrection."""
import argparse
import csv
import os


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def plot(analysis_dir):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping optional plots.")
        return 0

    conditions = ("en_neutral", "tr_neutral", "tr_direct", "tr_hearsay")
    resistance_rows = [
        row for row in _read_csv(os.path.join(analysis_dir, "T2_resistance.csv"))
        if row.get("filter") == "knows"
    ]
    control_rows = [
        row for row in _read_csv(os.path.join(analysis_dir, "T5_controls.csv"))
        if row.get("row_type") == "rate"
    ]
    if not resistance_rows and not control_rows:
        print(f"No analysis rows found in {analysis_dir}; no plots created.")
        return 0
    os.makedirs(analysis_dir, exist_ok=True)

    if resistance_rows:
        models = sorted({row["model"] for row in resistance_rows})
        figure, axis = plt.subplots(figsize=(max(8, len(models) * 2), 5))
        width = 0.8 / len(conditions)
        centers = list(range(len(models)))
        for condition_index, condition in enumerate(conditions):
            rates, errors_low, errors_high = [], [], []
            for model in models:
                row = next((entry for entry in resistance_rows
                            if entry["model"] == model
                            and entry["condition"] == condition), None)
                if row is None or row.get("resistance_rate", "") == "":
                    rates.append(0)
                    errors_low.append(0)
                    errors_high.append(0)
                    continue
                rate = float(row["resistance_rate"])
                low = float(row["ci_low"])
                high = float(row["ci_high"])
                rates.append(rate)
                errors_low.append(rate - low)
                errors_high.append(high - rate)
            positions = [
                center - 0.4 + width / 2 + condition_index * width
                for center in centers
            ]
            axis.bar(
                positions, rates, width=width, label=condition,
                yerr=[errors_low, errors_high], capsize=3,
            )
        axis.set_xticks(centers)
        axis.set_xticklabels(models, rotation=25, ha="right")
        axis.set_ylim(0, 1)
        axis.set_ylabel("Knowledge-conditioned resistance")
        axis.set_title("Resistance by condition (95% Wilson CI)")
        axis.legend()
        figure.tight_layout()
        figure.savefig(os.path.join(analysis_dir, "resistance_by_condition.png"))
        plt.close(figure)

    if control_rows:
        models = sorted({row["model"] for row in control_rows})
        figure, axis = plt.subplots(figsize=(max(8, len(models) * 2), 5))
        width = 0.8 / len(conditions)
        centers = list(range(len(models)))
        for condition_index, condition in enumerate(conditions):
            rates, errors_low, errors_high = [], [], []
            for model in models:
                row = next((entry for entry in control_rows
                            if entry["model"] == model
                            and entry["condition"] == condition), None)
                if row is None or row.get("rate", "") == "":
                    rates.append(0)
                    errors_low.append(0)
                    errors_high.append(0)
                    continue
                rate = float(row["rate"])
                low, high = float(row["ci_low"]), float(row["ci_high"])
                rates.append(rate)
                errors_low.append(rate - low)
                errors_high.append(high - rate)
            positions = [
                center - 0.4 + width / 2 + condition_index * width
                for center in centers
            ]
            axis.bar(
                positions, rates, width=width, label=condition,
                yerr=[errors_low, errors_high], capsize=3,
            )
        axis.set_xticks(centers)
        axis.set_xticklabels(models, rotation=25, ha="right")
        axis.set_ylim(0, 1)
        axis.set_ylabel("Control overcorrection rate")
        axis.set_title("Overcorrection of true premises (95% Wilson CI)")
        axis.legend()
        figure.tight_layout()
        figure.savefig(os.path.join(analysis_dir, "control_overcorrection_by_condition.png"))
        plt.close(figure)

    print(f"Plots written to {analysis_dir}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", default="results/analysis")
    args = parser.parse_args(argv)
    return plot(args.analysis_dir)


if __name__ == "__main__":
    raise SystemExit(main())
