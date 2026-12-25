"""Step 4: load both saved models and predict one test window.

python 4_predict_sample.py          uses window 0
python 4_predict_sample.py 250      uses window 250
"""
import sys

import joblib
import numpy as np
import keras

from har_data import (ACTIVITIES, MODELS, load_features, load_labels, load_signals)

needed = ["random_forest.joblib", "cnn.keras", "normalisation.npz"]
if not all((MODELS / f).exists() for f in needed):
    raise SystemExit("Saved models not found. Run steps 2 and 3 first.")

labels = load_labels("test")
index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if not 0 <= index < len(labels):
    raise SystemExit(f"Choose a window from 0 to {len(labels) - 1}.")

forest = joblib.load(MODELS / "random_forest.joblib")
cnn = keras.models.load_model(MODELS / "cnn.keras")
norm = np.load(MODELS / "normalisation.npz")

features = load_features("test")[index:index + 1]
signals = (load_signals("test")[index:index + 1] - norm["mean"]) / norm["std"]
forest_probs = forest.predict_proba(features)[0]
cnn_probs = cnn.predict(signals, verbose=0)[0]

print(f"\nTest window {index}. True activity: {ACTIVITIES[labels[index]]}\n")
print(f"{'Activity':<12}{'Random Forest':>15}{'CNN':>10}")
for name, a, b in zip(ACTIVITIES, forest_probs, cnn_probs):
    print(f"{name:<12}{a:>15.1%}{b:>10.1%}")
print(f"\nRandom Forest predicts: {ACTIVITIES[forest_probs.argmax()]}")
print(f"CNN predicts:           {ACTIVITIES[cnn_probs.argmax()]}")
