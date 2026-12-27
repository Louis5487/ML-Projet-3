import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Data")
SEED = 42
KM_PER_DEG = 111.2

GRID = [
    {"learning_rate": [0.10], "max_leaf_nodes": [15], "max_iter": [200], "min_samples_leaf": [20]},
    {"learning_rate": [0.05], "max_leaf_nodes": [31], "max_iter": [300], "min_samples_leaf": [20]},
    {"learning_rate": [0.05], "max_leaf_nodes": [15], "max_iter": [400], "min_samples_leaf": [50]},
    {"learning_rate": [0.03], "max_leaf_nodes": [31], "max_iter": [500], "min_samples_leaf": [50]},
]


def load_data(data_dir):
    train_tracks = pd.read_csv(os.path.join(data_dir, "train_tracks.csv"))
    train_static = pd.read_csv(os.path.join(data_dir, "train_static.csv"), index_col="track_id")
    train_labels = pd.read_csv(os.path.join(data_dir, "train_labels.csv"), index_col="track_id")
    test_tracks = pd.read_csv(os.path.join(data_dir, "test_tracks.csv"))
    test_static = pd.read_csv(os.path.join(data_dir, "test_static.csv"), index_col="track_id")
    return train_tracks, train_static, train_labels, test_tracks, test_static


def angle_diff(a, b):
    d = (a - b).abs() % 360
    return np.minimum(d, 360 - d)


def compute_features(tracks, static):
    df = tracks.sort_values(["track_id", "t"]).copy()
    df.loc[df["sog"] >= 102.2, "sog"] = np.nan
    df.loc[df["cog"] >= 360, "cog"] = np.nan
    df.loc[df["heading"] >= 360, "heading"] = np.nan

    g = df.groupby("track_id")
    dt = g["t"].diff()
    dy = g["lat"].diff() * KM_PER_DEG
    dx = g["lon"].diff() * KM_PER_DEG * np.cos(np.radians(df["lat"]))
    df["step_km"] = np.hypot(dx, dy)
    df["dt"] = dt
    df["speed_pos"] = df["step_km"] / (dt / 3600) / 1.852
    df["accel"] = g["sog"].diff().abs()
    moving = df["sog"] > 0.5
    df["turn"] = angle_diff(df["cog"], g["cog"].shift()).where(moving)
    df["drift"] = angle_diff(df["heading"], df["cog"]).where(moving)
    df["stopped"] = (df["sog"] < 0.5).astype(float)
    df["slow"] = df["sog"].between(0.5, 5).astype(float)
    df["fast"] = (df["sog"] > 15).astype(float)
    df["no_heading"] = df["heading"].isna().astype(float)

    g = df.groupby("track_id")
    X = pd.DataFrame(index=g.size().index)
    for col in ["sog", "turn", "accel", "drift", "speed_pos"]:
        X[f"{col}_mean"] = g[col].mean()
        X[f"{col}_std"] = g[col].std()
        for q in (0.1, 0.5, 0.9):
            X[f"{col}_q{int(q * 100)}"] = g[col].quantile(q)
    X["sog_max"] = g["sog"].max()
    for col in ["stopped", "slow", "fast"]:
        X[f"frac_{col}"] = g[col].mean()

    X["n_pos"] = g.size()
    X["duration"] = g["t"].max()
    X["gap_max"] = g["dt"].max()
    X["heading_missing"] = g["no_heading"].mean()

    X["dist_km"] = g["step_km"].sum()
    for col in ["lat", "lon"]:
        X[f"{col}_mean"] = g[col].mean()
        X[f"{col}_range"] = g[col].max() - g[col].min()
    first, last = g[["lat", "lon"]].first(), g[["lat", "lon"]].last()
    net = np.hypot((last["lat"] - first["lat"]) * KM_PER_DEG,
                   (last["lon"] - first["lon"]) * KM_PER_DEG * np.cos(np.radians(first["lat"])))
    X["net_km"] = net
    X["straightness"] = net / X["dist_km"].replace(0, np.nan)

    X = X.join(static[["length", "width"]])
    X["length_width_ratio"] = X["length"] / X["width"].replace(0, np.nan)
    return X


def brier_score(y, proba, classes):
    y = np.asarray(y)
    total = np.zeros(len(y))
    for k, c in enumerate(classes):
        total += ((y == c).astype(float) - proba[:, k]) ** 2
    return np.mean(total)


def make_search(X, y, groups, n_splits):
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    search = GridSearchCV(model, GRID, scoring="accuracy", cv=list(cv.split(X, y, groups)))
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


def write_submission(track_ids, predictions, probabilities, classes, estimated_score,
                     path="submissionGB.csv"):
    sub = pd.DataFrame({"Id": track_ids, "Predicted": predictions})
    for k, c in enumerate(classes):
        sub[f"P_{c}"] = probabilities[:, k]
    with open(path, "w") as f:
        f.write(",".join(sub.columns) + "\n")
        f.write(f"Estimated,{estimated_score:.4f}" + ",0" * len(classes) + "\n")
        sub.to_csv(f, index=False, header=False)
    print(f"Soumission écrite dans '{path}' ({len(sub)} trajectoires).")


if __name__ == "__main__":
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data(DATA_DIR)

    X_train = compute_features(train_tracks, train_static)
    labels = train_labels.loc[X_train.index]
    y = labels["label"].to_numpy()
    groups = labels["vessel_id"].to_numpy()
    X_test = compute_features(test_tracks, test_static)[X_train.columns]
    print(f"{X_train.shape[1]} attributs, {len(X_train)} trajectoires d'apprentissage, "
          f"{len(X_test)} de test")

    estimated_accuracy = nested_cv(X_train, y, groups)

    final = make_search(X_train, y, groups, n_splits=5)
    res = final.cv_results_
    for params, s in zip(res["params"], res["mean_test_score"]):
        print(f"  {s:.4f}  {params}")
    print("Configuration retenue :", final.best_params_)

    proba = final.predict_proba(X_test)
    classes = final.best_estimator_.classes_
    write_submission(X_test.index, classes[proba.argmax(axis=1)], proba, classes,
                     estimated_accuracy)
