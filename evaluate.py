"""Shared code: scores a model and saves its results."""
import matplotlib
matplotlib.use("Agg")       # save figures to files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)

from har_data import ACTIVITIES, OUTPUTS


def evaluate(name, results):
    """results looks like {"Training": (true labels, predicted labels), ...}"""
    rows = [{"Model": name, "Data": part,
             "Accuracy": accuracy_score(true, predicted),
             "Macro F1": f1_score(true, predicted, average="macro")}
            for part, (true, predicted) in results.items()]
    table = pd.DataFrame(rows).round(4)
    print("\n" + table.to_string(index=False))

    true, predicted = results["Test"]
    report = classification_report(true, predicted, labels=range(6),
                                   target_names=ACTIVITIES, digits=3, zero_division=0)
    print("\nTest results for each activity:\n" + report)

    short = name.lower().replace(" ", "_")
    table.to_csv(OUTPUTS / f"{short}_scores.csv", index=False)
    (OUTPUTS / f"{short}_report.txt").write_text(report)

    ConfusionMatrixDisplay.from_predictions(
        true, predicted, labels=range(6), display_labels=ACTIVITIES,
        cmap="Blues", xticks_rotation=45, colorbar=False)
    plt.title(f"{name}: test confusion matrix")
    plt.tight_layout()
    plt.savefig(OUTPUTS / f"{short}_confusion.png", dpi=200)
    plt.close()
    print(f"Saved scores, report and confusion matrix to '{OUTPUTS}'")