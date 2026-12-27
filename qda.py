import os
import sys

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gradient_boosting import brier_score, compute_features, load_data, write_submission

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Data")
SEED = 42

GRID = {
    "select__k": [10, 15, 20, 25, 30, 35],
    "qda__reg_param": [0.001, 0.01, 0.1, 0.3],
}


def make_search(X, y, groups, n_splits):
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("qda", QuadraticDiscriminantAnalysis()),
    ])
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipeline, GRID, scoring="accuracy", cv=list(cv.split(X, y, groups)))
    return search.fit(X, y)


def nested_cv(X, y, groups, n_splits=5):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes)))
    accs = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups), 1):
        search = make_search(X.iloc[tr], y[tr], groups[tr], n_splits=3)
        proba[te] = search.predict_proba(X.iloc[te])
        accs.append(accuracy_score(y[te], classes[proba[te].argmax(axis=1)]))
        print(f"  pli {k}/{n_splits} : accuracy = {accs[-1]:.4f}  {search.best_params_}")
    pred = classes[proba.argmax(axis=1)]
    acc = accuracy_score(y, pred)
    print(f"Accuracy (CV imbriquée) : {acc:.4f} (écart-type entre plis : {np.std(accs):.4f})")
    print(f"Score de Brier : {brier_score(y, proba, classes):.4f}")
    print("Matrice de confusion (lignes = vraie classe) :")
    print(pd.DataFrame(confusion_matrix(y, pred, labels=classes),
                       index=classes, columns=classes).to_string())
    return acc


if __name__ == "__main__":
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data(DATA_DIR)

    X_train = compute_features(train_tracks, train_static)
    labels = train_labels.loc[X_train.index]
    y = labels["label"].to_numpy()
    groups = labels["vessel_id"].to_numpy()
    X_test = compute_features(test_tracks, test_static)[X_train.columns]

    estimated_accuracy = nested_cv(X_train, y, groups)

    final = make_search(X_train, y, groups, n_splits=5)
    print("Configuration retenue :", final.best_params_)

    proba = final.predict_proba(X_test)
    classes = final.best_estimator_.classes_
    write_submission(X_test.index, classes[proba.argmax(axis=1)], proba, classes,
                     estimated_accuracy, path="submission_qda.csv")
