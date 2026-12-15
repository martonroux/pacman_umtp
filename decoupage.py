import os
import sys
import glob
import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def charger_parties(dossier):
    fichiers = sorted(glob.glob(os.path.join(dossier, "*.npz")))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier .npz dans {dossier}")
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


def resume(groupes, fichiers, idx_train, idx_val, idx_test):
    for nom, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        parties = sorted(set(groupes[idx]))
        print(f"{nom:5s} : {len(parties):2d} parties, {len(idx):5d} pas")
        for p in parties:
            print("        ", os.path.basename(fichiers[p]))


def sauvegarder(dossier_sortie, X, y, groupes, idx_train, idx_val, idx_test):
    os.makedirs(dossier_sortie, exist_ok=True)
    for nom, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        np.savez_compressed(os.path.join(dossier_sortie, f"{nom}.npz"),
                            X=X[idx], y=y[idx], groupes=groupes[idx])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python decoupage.py dossier_parties [dossier_sortie]")
        sys.exit(1)
    dossier = sys.argv[1]
    sortie = sys.argv[2] if len(sys.argv) > 2 else "donnees_decoupees"
    X, y, groupes, fichiers = charger_parties(dossier)
    idx_train, idx_val, idx_test = decouper_par_partie(groupes)
    resume(groupes, fichiers, idx_train, idx_val, idx_test)
    sauvegarder(sortie, X, y, groupes, idx_train, idx_val, idx_test)
    print(f"OK : aucune partie dans deux ensembles. Fichiers écrits dans {sortie}/")
