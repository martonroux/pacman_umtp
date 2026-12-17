import os
import sys
import glob
import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def load_games(folder):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.npz"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .npz files in {folder}")
    X, y, groups = [], [], []
    for i, f in enumerate(files):
        d = np.load(f, allow_pickle=False)
        states = d["states"][:-1]
        actions = d["actions"]
        assert len(states) == len(actions), f"{f}: states and actions have different lengths"
        X.append(states)
        y.append(actions)
        groups.append(np.full(len(actions), i))
    return np.concatenate(X), np.concatenate(y), np.concatenate(groups), files


def split_by_game(groups, test_size=0.2, val_size=0.2, seed=42):
    indices = np.arange(len(groups))

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    pos_rest, pos_test = next(gss.split(indices, groups=groups))
    idx_rest = indices[pos_rest]
    idx_test = indices[pos_test]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    pos_train, pos_val = next(gss2.split(idx_rest, groups=groups[idx_rest]))
    idx_train = idx_rest[pos_train]
    idx_val = idx_rest[pos_val]

    check_split(groups, idx_train, idx_val, idx_test)
    return idx_train, idx_val, idx_test


def check_split(groups, idx_train, idx_val, idx_test):
    g_train = set(groups[idx_train])
    g_val = set(groups[idx_val])
    g_test = set(groups[idx_test])
    assert not (g_train & g_test), f"Games in both train AND test: {g_train & g_test}"
    assert not (g_train & g_val), f"Games in both train AND val: {g_train & g_val}"
    assert not (g_val & g_test), f"Games in both val AND test: {g_val & g_test}"
    assert len(idx_train) + len(idx_val) + len(idx_test) == len(groups), "Some steps were lost"


def summarize(groups, files, idx_train, idx_val, idx_test):
    for name, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        games = sorted(set(groups[idx]))
        print(f"{name:5s}: {len(games):2d} games, {len(idx):5d} steps")
        for g in games:
            print("        ", os.path.basename(files[g]))


def save(output_folder, X, y, groups, idx_train, idx_val, idx_test):
    os.makedirs(output_folder, exist_ok=True)
    for name, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        np.savez_compressed(os.path.join(output_folder, f"{name}.npz"),
                            X=X[idx], y=y[idx], groups=groups[idx])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python split.py games_folder [output_folder]")
        sys.exit(1)
    folder = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else "split_data"
    X, y, groups, files = load_games(folder)
    idx_train, idx_val, idx_test = split_by_game(groups)
    summarize(groups, files, idx_train, idx_val, idx_test)
    save(output, X, y, groups, idx_train, idx_val, idx_test)
    print(f"OK: no game appears in two sets. Files written to {output}/")
