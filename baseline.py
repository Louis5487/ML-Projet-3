import os
import sys

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gradient_boosting import brier_score
from starter_code import compute_features, load_data

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Data")
SEED = 42


def cross_validate(X, y, groups, n_splits=5):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes)))
    accs = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups), 1):
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              KNeighborsClassifier(n_neighbors=1))
        proba[te] = model.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])
        accs.append(accuracy_score(y[te], classes[proba[te].argmax(axis=1)]))
        print(f"  pli {k}/{n_splits} : accuracy = {accs[-1]:.4f}")
    acc = accuracy_score(y, classes[proba.argmax(axis=1)])
    print(f"Accuracy (CV)  : {acc:.4f} (écart-type entre plis : {np.std(accs):.4f})")
    print(f"Score de Brier : {brier_score(y, proba, classes):.4f}")


if __name__ == "__main__":
    train_tracks, train_static, train_labels, _, _ = load_data(DATA_DIR)

    X_train = compute_features(train_tracks, train_static)
    labels = train_labels.loc[X_train.index]
    cross_validate(X_train, labels["label"].to_numpy(), labels["vessel_id"].to_numpy())
