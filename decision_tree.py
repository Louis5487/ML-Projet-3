import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from gradient_boosting import brier_score, compute_features, load_data, write_submission

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Data")
SEED = 42

GRID = {
    "max_depth": [5, 10, 15, None],
    "min_samples_leaf": [5, 20, 50],
}


def make_search(X, y, groups, n_splits):
    tree = DecisionTreeClassifier(random_state=SEED)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    search = GridSearchCV(tree, GRID, scoring="accuracy", cv=list(cv.split(X, y, groups)),
                          return_train_score=True)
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
    res = final.cv_results_
    for params, tr, va in zip(res["params"], res["mean_train_score"], res["mean_test_score"]):
        print(f"  apprentissage {tr:.4f}  validation {va:.4f}  {params}")
    print("Configuration retenue :", final.best_params_)

    proba = final.predict_proba(X_test)
    classes = final.best_estimator_.classes_
    write_submission(X_test.index, classes[proba.argmax(axis=1)], proba, classes,
                     estimated_accuracy, path="submission_tree.csv")
