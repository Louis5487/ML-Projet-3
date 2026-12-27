import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from torch import nn

from gradient_boosting import brier_score, load_data, write_submission

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Data")
SEED = 42
KM_PER_DEG = 111.2
BATCH_SIZE = 128
MAX_EPOCHS = 60
PATIENCE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4


def build_arrays(tracks, static, max_len):
    df = tracks.sort_values(["track_id", "t"]).copy()
    df.loc[df["sog"] >= 102.2, "sog"] = np.nan
    df.loc[df["cog"] >= 360, "cog"] = np.nan
    df.loc[df["heading"] >= 360, "heading"] = np.nan

    g = df.groupby("track_id")
    cog = np.radians(df["cog"])
    drift = np.radians(df["heading"] - df["cog"])
    turn = np.radians(g["cog"].diff())
    channels = pd.DataFrame({
        "sog": df["sog"],
        "accel": g["sog"].diff(),
        "cog_sin": np.sin(cog), "cog_cos": np.cos(cog),
        "turn_sin": np.sin(turn), "turn_cos": np.cos(turn),
        "drift_sin": np.sin(drift), "drift_cos": np.cos(drift),
        "no_heading": df["heading"].isna().astype(float),
        "dt": g["t"].diff() / 300.0,
        "dy": g["lat"].diff() * KM_PER_DEG,
        "dx": g["lon"].diff() * KM_PER_DEG * np.cos(np.radians(df["lat"])),
        "lat": df["lat"], "lon": df["lon"],
    })

    seq = np.zeros((len(static), max_len, channels.shape[1]), dtype=np.float32)
    mask = np.zeros((len(static), max_len), dtype=np.float32)
    row = {track_id: i for i, track_id in enumerate(static.index)}
    for track_id, part in channels.groupby(df["track_id"]):
        n = len(part)
        seq[row[track_id], :n] = part.to_numpy(dtype=np.float32)
        mask[row[track_id], :n] = 1.0

    stat = np.stack([np.log1p(static["length"]), np.log1p(static["width"]),
                     static["length"].isna(), static["width"].isna()], axis=1)
    return seq.transpose(0, 2, 1), mask, stat.astype(np.float32)


def fit_scaler(seq, mask, stat):
    m_seq, s_seq = [], []
    for c in range(seq.shape[1]):
        values = seq[:, c, :][mask == 1]
        m_seq.append(np.nanmean(values))
        s_seq.append(np.nanstd(values) + 1e-6)
    return m_seq, s_seq, np.nanmean(stat, axis=0), np.nanstd(stat, axis=0) + 1e-6


def scale(seq, mask, stat, scaler):
    m_seq, s_seq, m_stat, s_stat = scaler
    seq = seq.copy()
    for c in range(seq.shape[1]):
        seq[:, c, :] = np.nan_to_num((seq[:, c, :] - m_seq[c]) / s_seq[c]) * mask
    stat = np.nan_to_num((stat - m_stat) / s_stat)
    return (torch.tensor(seq, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32),
            torch.tensor(stat, dtype=torch.float32))


class CNN(nn.Module):
    def __init__(self, n_channels, n_static, n_classes, max_len):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels + 1, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Flatten())
        n_flat = 128 * (max_len // 2 // 2)
        self.head = nn.Sequential(
            nn.Linear(n_flat + n_static, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes))

    def forward(self, seq, mask, stat):
        x = torch.cat([seq, mask.unsqueeze(1)], dim=1)
        return self.head(torch.cat([self.features(x), stat], dim=1))


def predict_proba(model, data):
    seq, mask, stat = data
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(seq), 1024):
            logits = model(seq[i:i + 1024], mask[i:i + 1024], stat[i:i + 1024])
            out.append(torch.softmax(logits, 1))
    return torch.cat(out).numpy().astype(float)


def train(data, y, n_epochs, val_data=None, val_y=None):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    seq, mask, stat = data
    model = CNN(seq.shape[1], stat.shape[1], 6, seq.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    target = torch.tensor(y)
    best_loss, best_epoch, best_state = np.inf, n_epochs, None

    for epoch in range(1, n_epochs + 1):
        model.train()
        order = np.random.permutation(len(y))
        for i in range(0, len(order), BATCH_SIZE):
            b = torch.from_numpy(order[i:i + BATCH_SIZE])
            opt.zero_grad()
            loss_fn(model(seq[b], mask[b], stat[b]), target[b]).backward()
            opt.step()
        if val_data is None:
            continue
        p = predict_proba(model, val_data)
        loss = -np.mean(np.log(p[np.arange(len(p)), val_y] + 1e-12))
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def take(arrays, idx):
    seq, mask, stat = arrays
    return seq[idx], mask[idx], stat[idx]


def cross_validate(arrays, y, groups, n_splits=5):
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    proba = np.zeros((len(y), 6))
    epochs, accs = [], []
    for k, (tr, te) in enumerate(outer.split(y, y, groups), 1):
        inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SEED)
        fit, va = list(inner.split(tr, y[tr], groups[tr]))[0]
        fit, va = tr[fit], tr[va]
        scaler = fit_scaler(*take(arrays, fit))
        model, best = train(scale(*take(arrays, fit), scaler), y[fit], MAX_EPOCHS,
                            scale(*take(arrays, va), scaler), y[va])
        proba[te] = predict_proba(model, scale(*take(arrays, te), scaler))
        epochs.append(best)
        accs.append(np.mean(proba[te].argmax(1) == y[te]))
        print(f"  pli {k}/{n_splits} : accuracy = {accs[-1]:.4f} ({best} époques)")

    acc = np.mean(proba.argmax(1) == y)
    print(f"Accuracy (CV) : {acc:.4f} (écart-type entre plis : {np.std(accs):.4f})")
    print(f"Score de Brier : {brier_score(y, proba, np.arange(6)):.4f}")
    return acc, int(np.median(epochs))


if __name__ == "__main__":
    torch.manual_seed(SEED)
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data(DATA_DIR)

    max_len = int(max(train_tracks.groupby("track_id").size().max(),
                      test_tracks.groupby("track_id").size().max()))
    arrays = build_arrays(train_tracks, train_static, max_len)
    test_arrays = build_arrays(test_tracks, test_static, max_len)

    labels = train_labels.loc[train_static.index]
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels["label"])
    classes = encoder.classes_
    groups = labels["vessel_id"].to_numpy()
    print(f"{len(y)} trajectoires d'apprentissage, {len(test_static)} de test, "
          f"longueur maximale {max_len}")

    estimated_accuracy, n_epochs = cross_validate(arrays, y, groups)

    scaler = fit_scaler(*arrays)
    model, _ = train(scale(*arrays, scaler), y, n_epochs)
    proba = predict_proba(model, scale(*test_arrays, scaler))

    write_submission(test_static.index, classes[proba.argmax(1)], proba, classes,
                     estimated_accuracy, "submission_cnn.csv")
