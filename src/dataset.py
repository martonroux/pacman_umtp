from pathlib import Path

import keras
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(data_dir, return_groups=False):
    xs, ys, groups = [], [], []
    paths = sorted(Path(data_dir).rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz file found in {data_dir}")
    for game_id, path in enumerate(paths):
        with np.load(path) as data:
            states = data["states"][:-1]
            actions = data["actions"]
        if len(states) != len(actions):
            raise ValueError(f"{path}: {len(states)} states but {len(actions)} actions")
        xs.append(states.reshape(len(states), -1).astype(np.float32))
        ys.append(actions.astype(np.int32))
        groups.append(np.full(len(actions), game_id))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if return_groups:
        return x, y, np.concatenate(groups)
    return x, y


def split_by_game(groups, test_size=0.2, val_size=0.2, seed=42):
    games = np.unique(groups)
    if len(games) < 3:
        raise ValueError(f"{len(games)} game(s) found: at least 3 are needed (train, val, test)")

    games_rest, games_test = train_test_split(games, test_size=test_size, random_state=seed)
    games_train, games_val = train_test_split(games_rest, test_size=val_size, random_state=seed)

    idx_train = np.where(np.isin(groups, games_train))[0]
    idx_val = np.where(np.isin(groups, games_val))[0]
    idx_test = np.where(np.isin(groups, games_test))[0]

    check_split(groups, idx_train, idx_val, idx_test)
    return idx_train, idx_val, idx_test


def check_split(groups, idx_train, idx_val, idx_test):
    g_train, g_val, g_test = set(groups[idx_train]), set(groups[idx_val]), set(groups[idx_test])
    assert not (g_train & g_test), f"Games in both train and test: {g_train & g_test}"
    assert not (g_train & g_val), f"Games in both train and val: {g_train & g_val}"
    assert not (g_val & g_test), f"Games in both val and test: {g_val & g_test}"
    assert len(idx_train) + len(idx_val) + len(idx_test) == len(groups), "Some steps were lost"


class PacmanDataset(keras.utils.PyDataset):
    def __init__(self, x, y, batch_size=64, shuffle=False, seed=42, **kwargs):
        super().__init__(**kwargs)
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(x))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.x) / self.batch_size))

    def __getitem__(self, i):
        batch = self.indices[i * self.batch_size:(i + 1) * self.batch_size]
        return self.x[batch], self.y[batch]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)


def make_datasets(data_dir, batch_size=64, test_size=0.2, val_size=0.2, seed=42):
    x, y, groups = load_data(data_dir, return_groups=True)
    idx_train, idx_val, idx_test = split_by_game(groups, test_size, val_size, seed)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x[idx_train]).astype(np.float32)
    x_val = scaler.transform(x[idx_val]).astype(np.float32)
    x_test = scaler.transform(x[idx_test]).astype(np.float32)

    train = PacmanDataset(x_train, y[idx_train], batch_size, shuffle=True, seed=seed)
    val = PacmanDataset(x_val, y[idx_val], batch_size)
    test = PacmanDataset(x_test, y[idx_test], batch_size)
    return train, val, test, scaler