import os
import keras
import numpy as np
from sklearn.preprocessing import StandardScaler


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


def load_files(data_dir):
    train_path = os.path.join(data_dir, "train.npz")
    val_path = os.path.join(data_dir, "val.npz")
    test_path = os.path.join(data_dir, "test.npz")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Le fichier 'train.npz' n'existe pas dans le dossier {data_dir}. Avez-vous oublié d'"
                                f"exécuter le splitting? (python utils/splitting.py <src> <dest>")
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"Le fichier 'val.npz' n'existe pas dans le dossier {data_dir}. Avez-vous oublié d'"
                                f"exécuter le splitting? (python utils/splitting.py <src> <dest>")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Le fichier 'test.npz' n'existe pas dans le dossier {data_dir}. Avez-vous oublié d'"
                                f"exécuter le splitting? (python utils/splitting.py <src> <dest>")
    train_data = np.load(train_path)
    val_data = np.load(val_path)
    test_data = np.load(test_path)
    return train_data, val_data, test_data


def make_datasets(data_dir, batch_size=64, seed=42):
    train_data, val_data, test_data = load_files(data_dir)

    X_train, y_train = train_data['X'], train_data['y']
    X_val, y_val = val_data['X'], val_data['y']
    X_test, y_test = test_data['X'], test_data['y']

    X_train = X_train.reshape(len(X_train), -1)
    X_val = X_val.reshape(len(X_train), -1)
    X_test = X_test.reshape(len(X_train), -1)

    scaler = StandardScaler()
    X_train_fit = scaler.fit_transform(X_train).astype(np.float32)
    X_val_fit = scaler.transform(X_val).astype(np.float32)
    X_test_fit = scaler.transform(X_test).astype(np.float32)

    train = PacmanDataset(X_train_fit, y_train, batch_size, shuffle=True, seed=seed)
    val = PacmanDataset(X_val_fit, y_val, batch_size)
    test = PacmanDataset(X_test_fit, y_test, batch_size)
    return train, val, test, scaler
