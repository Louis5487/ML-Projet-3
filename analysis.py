import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import gradient_boosting
import qda
from gradient_boosting import brier_score, compute_features, load_data

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Data")
OUT_DIR = os.path.join(HERE, "report")
SEED = 42
STATIC = ["length", "width", "length_width_ratio"]
N_TREES = [10, 50, 100, 200, 300, 400, 500, 700, 1000]


def final_config(n_iter=500):
    return HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=31, max_iter=n_iter,
                                          min_samples_leaf=50, early_stopping=False,
                                          random_state=SEED)


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=200)
    plt.close()


def folds(X, y, groups):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(cv.split(X, y, groups))


def explore(tracks, static, labels, X, y):
    print("== Exploration")
    print(pd.DataFrame({"trajectoires": labels["label"].value_counts(),
                        "navires": labels.groupby("label")["vessel_id"].nunique()}).to_string())
    print("Navires :", labels["vessel_id"].nunique())
    print("Trajectoires par navire :", labels.groupby("vessel_id").size().describe().to_dict())
    print("Positions par trajectoire :", X["n_pos"].describe().to_dict())
    print("Valeurs manquantes (positions) :", tracks.isna().mean().round(4).to_dict())
    print("cog = 360 :", (tracks["cog"] >= 360).mean())
    print("Trajectoires avec un trou > 10 min :", (X["gap_max"] > 600).mean())
    print("Dimensions manquantes :", static["length"].isna().mean())
    print("Dimensions manquantes par classe :", X["length"].isna().groupby(y).mean().round(4).to_dict())
    print(X.groupby(y)[["length", "length_width_ratio", "sog_q50", "frac_stopped",
                        "straightness"]].median().round(3).to_string())
    print(X.groupby(y)["heading_missing"].mean().round(3).to_string())


def plot_examples(tracks, labels, classes):
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2))
    for ax, c in zip(axes.ravel(), classes):
        for i in labels.index[labels["label"] == c][:5]:
            t = tracks[tracks["track_id"] == i]
            ax.plot(t["lon"] - t["lon"].iloc[0], t["lat"] - t["lat"].iloc[0], marker=".",
                    markersize=3, linewidth=1)
        ax.set_title(c)
        ax.set_xlabel("lon $-$ lon$_0$ (degrees)")
        ax.set_ylabel("lat $-$ lat$_0$ (degrees)")
    save("fig_examples.png")


def plot_features(X, y, classes):
    names = {"length": "Length (m)", "length_width_ratio": "Length / width",
             "sog_q50": "Median speed (knots)", "frac_stopped": "Fraction of positions stopped",
             "straightness": "Straightness", "heading_missing": "Fraction of missing headings"}
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2))
    for ax, (col, title) in zip(axes.ravel(), names.items()):
        ax.boxplot([X.loc[y == c, col].dropna() for c in classes], showfliers=False)
        ax.set_xticks(range(1, 7), [c[:4] + "." for c in classes])
        ax.set_title(title)
    save("fig_features.png")


def plot_complexity(X, y, groups):
    depths = list(range(2, 21, 2))
    tree = np.zeros((2, 5, len(depths)))
    boost = np.zeros((2, 5, len(N_TREES)))
    brier = np.zeros((5, len(N_TREES)))
    classes = np.unique(y)
    for k, (tr, te) in enumerate(folds(X, y, groups)):
        for d, depth in enumerate(depths):
            m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5,
                                       random_state=SEED).fit(X.iloc[tr], y[tr])
            tree[0, k, d] = m.score(X.iloc[tr], y[tr])
            tree[1, k, d] = m.score(X.iloc[te], y[te])
        for t, n in enumerate(N_TREES):
            m = final_config(n).fit(X.iloc[tr], y[tr])
            boost[0, k, t] = m.score(X.iloc[tr], y[tr])
            boost[1, k, t] = m.score(X.iloc[te], y[te])
            brier[k, t] = brier_score(y[te], m.predict_proba(X.iloc[te]), classes)
    tree, boost, brier = tree.mean(axis=1), boost.mean(axis=1), brier.mean(axis=0)
    print("== Complexité")
    for d, a, b in zip(depths, tree[0], tree[1]):
        print(f"  arbre, profondeur {d} : apprentissage {a:.4f}  validation {b:.4f}")
    for t, n in enumerate(N_TREES):
        print(f"  boosting, {n} itérations : apprentissage {boost[0, t]:.4f}  "
              f"validation {boost[1, t]:.4f}  Brier {brier[t]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    axes[0].plot(depths, tree[0], "o-", label="Training folds")
    axes[0].plot(depths, tree[1], "o-", label="Test fold")
    axes[0].set_xticks(depths)
    axes[0].set_xlabel("Maximum depth of the tree")
    axes[0].set_title("Decision tree")
    axes[1].plot(N_TREES, boost[0], "o-", label="Training folds")
    axes[1].plot(N_TREES, boost[1], "o-", label="Test fold")
    axes[1].axvline(500, color="gray", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Number of boosting iterations")
    axes[1].set_title("Gradient boosting")
    for ax in axes:
        ax.set_ylabel("Accuracy")
        ax.legend(loc="lower right")
    save("fig_complexity.png")


def qda_details(X, y, groups):
    print("== QDA")
    search = qda.make_search(X, y, groups, n_splits=5)
    res = search.cv_results_
    grid = pd.DataFrame({"k": res["param_select__k"], "reg": res["param_qda__reg_param"],
                         "acc": res["mean_test_score"]})
    print(grid.pivot(index="k", columns="reg", values="acc").round(4).to_string())
    print("Meilleurs paramètres :", search.best_params_)
    X_scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    selector = SelectKBest(f_classif, k=search.best_params_["select__k"]).fit(X_scaled, y)
    print("Attributs retenus :", list(X.columns[selector.get_support()]))


def final_model(X, y, groups, classes):
    print("== Modèle final (CV imbriquée)")
    proba = np.zeros((len(y), 6))
    for tr, te in folds(X, y, groups):
        search = gradient_boosting.make_search(X.iloc[tr], y[tr], groups[tr], n_splits=3)
        proba[te] = search.predict_proba(X.iloc[te])
    pred = classes[proba.argmax(axis=1)]
    print(f"Accuracy {accuracy_score(y, pred):.4f}  Brier {brier_score(y, proba, classes):.4f}")
    cm = confusion_matrix(y, pred, labels=classes)
    for c, name in enumerate(classes):
        print(f"  {name} rappel {cm[c, c] / cm[c].sum():.3f}  précision {cm[c, c] / cm[:, c].sum():.3f}")
    pred_big = (pred == "Cargo") | (pred == "Tanker")
    true_big = (y == "Cargo") | (y == "Tanker")
    print("Accuracy si Cargo et Tanker sont confondus :", np.mean((pred == y) | (pred_big & true_big)))

    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ConfusionMatrixDisplay(norm, display_labels=classes).plot(ax=ax, cmap="Blues", values_format=".2f",
                                                              colorbar=False)
    plt.xticks(rotation=35, ha="right")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    save("fig_confusion.png")


def score(X, y, splits):
    classes = np.unique(y)
    proba, accs = np.zeros((len(y), 6)), []
    for tr, te in splits:
        proba[te] = final_config().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])
        accs.append(np.mean(classes[proba[te].argmax(axis=1)] == y[te]))
    acc = np.mean(classes[proba.argmax(axis=1)] == y)
    return f"accuracy {acc:.4f} (écart-type {np.std(accs):.4f})  Brier {brier_score(y, proba, classes):.4f}"


def experiments(X, y, groups):
    print("== Groupes d'attributs")
    splits = folds(X, y, groups)
    movement = [c for c in X.columns if c not in STATIC]
    location = ["lat_mean", "lon_mean"]
    for name, cols in (("statiques", STATIC), ("trajectoire", movement),
                       ("tous sauf la zone", [c for c in X.columns if c not in location]),
                       ("tous", list(X.columns))):
        print(f"  {name} ({len(cols)}) : {score(X[cols], y, splits)}")
    print("== Plis groupés par navire ou non")
    random = KFold(n_splits=5, shuffle=True, random_state=SEED).split(X)
    print("  par navire :", score(X, y, splits))
    print("  par trajectoire :", score(X, y, random))


if __name__ == "__main__":
    train_tracks, train_static, train_labels, _, _ = load_data(DATA_DIR)
    X_train = compute_features(train_tracks, train_static)
    labels = train_labels.loc[X_train.index]
    y = labels["label"].to_numpy()
    groups = labels["vessel_id"].to_numpy()
    classes = np.unique(y)

    explore(train_tracks, train_static, labels, X_train, y)
    plot_examples(train_tracks, labels, classes)
    plot_features(X_train, y, classes)
    qda_details(X_train, y, groups)
    experiments(X_train, y, groups)
    final_model(X_train, y, groups, classes)
    plot_complexity(X_train, y, groups)
