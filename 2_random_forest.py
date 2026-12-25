"""Step 2: train, test and save the Random Forest (561 engineered features)."""
import joblib
from sklearn.ensemble import RandomForestClassifier

from evaluate import evaluate
from har_data import (MODELS, SEED, load_features, load_labels, load_volunteers,
                      validation_mask)

X, y = load_features("train"), load_labels("train")
X_test, y_test = load_features("test"), load_labels("test")

is_val = validation_mask(load_volunteers("train"))
X_train, y_train = X[~is_val], y[~is_val]
X_val, y_val = X[is_val], y[is_val]

model = RandomForestClassifier(
    n_estimators=300,       # number of trees
    criterion="gini",       # how the quality of a split is measured
    max_features="sqrt",    # random features tried at each split (about 23 of 561)
    random_state=SEED,      # same result every run
    n_jobs=-1)              # use every CPU core
model.fit(X_train, y_train)

evaluate("Random Forest", {
    "Training": (y_train, model.predict(X_train)),
    "Validation": (y_val, model.predict(X_val)),
    "Test": (y_test, model.predict(X_test))})

joblib.dump(model, MODELS / "random_forest.joblib")
print(f"Saved the model to '{MODELS}'")