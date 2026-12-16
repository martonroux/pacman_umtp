import os
import glob
import numpy as np
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit


def charger_parties(dossier):
    fichiers = sorted(glob.glob(os.path.join(dossier, "*.npz")))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier .npz dans {dossier}")
    if len(fichiers) < 3:
        raise ValueError(f"{len(fichiers)} partie(s) trouvée(s) dans {dossier} : il en faut au moins 3 (train, val, test)")
    X, y, groupes = [], [], []
    for i, f in enumerate(fichiers):
        d = np.load(f, allow_pickle=False)
        etats = d["states"][:-1]
        actions = d["actions"]
        assert len(etats) == len(actions), f"{f} : états et actions de tailles différentes"
        X.append(etats)
        y.append(actions)
        groupes.append(np.full(len(actions), i))
    return np.concatenate(X), np.concatenate(y), np.concatenate(groupes), fichiers


def decouper_par_partie(groupes, taille_test=0.2, taille_val=0.2, graine=42):
    indices = np.arange(len(groupes))

    gss = GroupShuffleSplit(n_splits=1, test_size=taille_test, random_state=graine)
    pos_reste, pos_test = next(gss.split(indices, groups=groupes))
    idx_reste = indices[pos_reste]
    idx_test = indices[pos_test]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=taille_val, random_state=graine)
    pos_train, pos_val = next(gss2.split(idx_reste, groups=groupes[idx_reste]))
    idx_train = idx_reste[pos_train]
    idx_val = idx_reste[pos_val]

    verifier_decoupage(groupes, idx_train, idx_val, idx_test)
    return idx_train, idx_val, idx_test


def verifier_decoupage(groupes, idx_train, idx_val, idx_test):
    p_train = set(groupes[idx_train])
    p_val = set(groupes[idx_val])
    p_test = set(groupes[idx_test])
    assert not (p_train & p_test), f"Parties en train ET test : {p_train & p_test}"
    assert not (p_train & p_val), f"Parties en train ET val : {p_train & p_val}"
    assert not (p_val & p_test), f"Parties en val ET test : {p_val & p_test}"
    assert len(idx_train) + len(idx_val) + len(idx_test) == len(groupes), "Des pas ont été perdus"


def creer_datasets(X, y, idx_train, idx_val, idx_test, batch_size=64, graine=42):
    X = X.astype("float32")
    y = y.astype("int32")

    train = tf.data.Dataset.from_tensor_slices((X[idx_train], y[idx_train]))
    train = train.shuffle(len(idx_train), seed=graine).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val = tf.data.Dataset.from_tensor_slices((X[idx_val], y[idx_val]))
    val = val.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test = tf.data.Dataset.from_tensor_slices((X[idx_test], y[idx_test]))
    test = test.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train, val, test


def preparer_donnees(dossier, batch_size=64, graine=42):
    X, y, groupes, fichiers = charger_parties(dossier)
    idx_train, idx_val, idx_test = decouper_par_partie(groupes, graine=graine)
    return creer_datasets(X, y, idx_train, idx_val, idx_test, batch_size, graine)
