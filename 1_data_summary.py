"""Step 1: shape of the data and the balance of the six activities."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from har_data import (ACTIVITIES, OUTPUTS, load_features, load_labels,
                      load_signals, load_volunteers)

counts, people = {}, {}
for part in ["train", "test"]:
    features, signals = load_features(part), load_signals(part)
    labels, volunteers = load_labels(part), load_volunteers(part)
    people[part] = set(volunteers.tolist())
    counts[part.capitalize()] = np.bincount(labels, minlength=6)
    missing = int(np.isnan(features).sum() + np.isnan(signals).sum())
    print(f"{part}: features {features.shape}, signals {signals.shape}, "
          f"volunteers {len(people[part])}, missing values {missing}")

print("Volunteers in both sets:", sorted(people["train"] & people["test"]) or "none")

table = pd.DataFrame(counts, index=ACTIVITIES)
table["Train %"] = (100 * table["Train"] / table["Train"].sum()).round(1)
table["Test %"] = (100 * table["Test"] / table["Test"].sum()).round(1)
print("\n" + table.to_string())
table.to_csv(OUTPUTS / "class_counts.csv")

ax = table[["Train", "Test"]].plot.bar(rot=30, figsize=(8, 4.5),
                                       color=["#2a6fbb", "#e08a2e"])
ax.set(xlabel="Activity", ylabel="Number of windows",
       title="Windows per activity in the training and test sets")
plt.tight_layout()
plt.savefig(OUTPUTS / "figure1_class_counts.png", dpi=200)
print(f"\nSaved figure1_class_counts.png to '{OUTPUTS}'")