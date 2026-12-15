from pathlib import Path

import numpy as np


def load_data(data_dir):
    xs, ys = [], []
    for path in sorted(Path(data_dir).rglob("*.npz")):
        with np.load(path) as data:
            states = data["states"][:-1]
            actions = data["actions"]
        xs.append(states.reshape(len(states), -1).astype(np.float32))
        ys.append(actions.astype(np.int32))
    return np.concatenate(xs), np.concatenate(ys)
