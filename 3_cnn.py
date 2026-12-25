"""Step 3: train, test and save the 1D CNN (raw signals)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from evaluate import evaluate
from har_data import (MODELS, OUTPUTS, SEED, load_labels, load_signals,
                      load_volunteers, validation_mask)

keras.utils.set_random_seed(SEED)

X, y = load_signals("train"), load_labels("train")
X_test, y_test = load_signals("test"), load_labels("test")

is_val = validation_mask(load_volunteers("train"))
X_train, y_train = X[~is_val], y[~is_val]
X_val, y_val = X[is_val], y[is_val]

# Normalise each channel using the training data only, then save the numbers
# so that step 4 can treat new data in exactly the same way.
mean, std = X_train.mean(axis=(0, 1)), X_train.std(axis=(0, 1))
np.savez(MODELS / "normalisation.npz", mean=mean, std=std)
X_train, X_val, X_test = [(a - mean) / std for a in (X_train, X_val, X_test)]

model = keras.Sequential([
    keras.Input(shape=(128, 9)),                    # 128 time steps, 9 channels
    layers.Conv1D(64, 5, activation="relu"),        # 64 filters, 5 steps wide
    layers.MaxPooling1D(2),
    layers.Conv1D(128, 5, activation="relu"),       # 128 filters, 5 steps wide
    layers.MaxPooling1D(2),
    layers.Flatten(),
    layers.Dropout(0.5),                            # reduces overfitting
    layers.Dense(100, activation="relu"),
    layers.Dense(6, activation="softmax"),          # one probability per activity
])
# "sparse" = categorical cross-entropy for labels stored as 0-5
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

stop_early = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=6, restore_best_weights=True)
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=50, batch_size=64, callbacks=[stop_early], verbose=2)


def predict(data):
    return model.predict(data, verbose=0).argmax(axis=1)


evaluate("CNN", {"Training": (y_train, predict(X_train)),
                 "Validation": (y_val, predict(X_val)),
                 "Test": (y_test, predict(X_test))})

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric in zip(axes, ["loss", "accuracy"]):
    epochs = range(1, len(history.history[metric]) + 1)
    ax.plot(epochs, history.history[metric], label="Training")
    ax.plot(epochs, history.history[f"val_{metric}"], label="Validation")
    ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"CNN {metric}")
    ax.legend()
plt.tight_layout()
plt.savefig(OUTPUTS / "cnn_training_curves.png", dpi=200)

model.save(MODELS / "cnn.keras")
print(f"Saved the model to '{MODELS}'")