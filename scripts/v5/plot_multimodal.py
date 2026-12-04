"""Draw the paired synthetic-speech measurements from the V5 summary."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TREATMENTS = (("raw", "Brut", "#006A87"), ("fir5", "FIR 5 coefficients", "#AF4200"))


def draw(summary, output):
    snr_levels = summary["config"]["snr_db"]
    records = {(row["treatment"], row["snr_db"]): row for row in summary["spoken"]}
    positions = np.arange(len(snr_levels))
    with plt.rc_context({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "geopolicy-v5"}):
        figure, (error_axis, outcome_axis) = plt.subplots(
            2, 1, figsize=(7.1, 5.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]},
        )
        for index, (treatment, label, color) in enumerate(TREATMENTS):
            rows = [records[treatment, snr] for snr in snr_levels]
            error_axis.plot(
                positions, [100 * row["wer"] for row in rows], marker=("o", "s")[index],
                linewidth=2, color=color, label=label,
            )
            for metric_index, (key, name) in enumerate(
                (("recall_at_1", "Recall@1"), ("success_rate", "Placement"))
            ):
                offset = 0.18 * (2 * index + metric_index - 1.5)
                outcome_axis.bar(
                    positions + offset, [100 * row[key] for row in rows], width=0.16,
                    color=color if metric_index == 0 else "white", edgecolor=color,
                    hatch="///" if metric_index else None, linewidth=1.1,
                    label=f"{name} · {label}",
                )
        error_axis.set_ylabel("WER (%)")
        error_axis.set_title("Transcription", loc="left", fontweight="bold")
        maximum = max(row["wer"] for row in records.values()) * 100
        error_axis.set_ylim(0, max(100, np.ceil(maximum / 10) * 10 + 5))
        error_axis.legend(loc="upper left", frameon=False, ncol=2)
        outcome_axis.set_ylabel("Requêtes (%)")
        outcome_axis.set_xlabel("Rapport signal/bruit (dB)")
        outcome_axis.set_title("Recherche et réussite dans MuJoCo", loc="left", fontweight="bold")
        labels = ["Propre" if value is None else str(value) for value in snr_levels]
        outcome_axis.set_xticks(positions, labels)
        outcome_axis.set_ylim(0, 100)
        outcome_axis.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)
        for axis in (error_axis, outcome_axis):
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#E0E5E8")
            axis.set_axisbelow(True)
        figure.tight_layout(h_pad=1.3)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, metadata={"Date": None} if output.suffix == ".svg" else None)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8") as source:
        draw(json.load(source), args.output)


if __name__ == "__main__":
    main()
