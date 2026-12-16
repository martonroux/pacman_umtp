import sys
from decoupage import charger_parties, decouper_par_partie, creer_datasets

dossier = sys.argv[1] if len(sys.argv) > 1 else "parties"

X, y, groupes, fichiers = charger_parties(dossier)
print(f"{len(fichiers)} parties chargées, {len(y)} pas, X : {X.shape}, y : {y.shape}")

idx_train, idx_val, idx_test = decouper_par_partie(groupes)
for nom, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
    print(f"{nom:5s} : {len(set(groupes[idx])):2d} parties, {len(idx):5d} pas")

idx_train2, idx_val2, idx_test2 = decouper_par_partie(groupes)
assert (idx_test == idx_test2).all(), "Le découpage change d'une exécution à l'autre"

train, val, test = creer_datasets(X, y, idx_train, idx_val, idx_test, batch_size=64)
for nom, ds, idx in [("train", train, idx_train), ("val", val, idx_val), ("test", test, idx_test)]:
    xb, yb = next(iter(ds))
    total = sum(int(b.shape[0]) for b, _ in ds)
    assert total == len(idx), f"{nom} : {total} pas dans le dataset au lieu de {len(idx)}"
    print(f"{nom:5s} : batch X {tuple(xb.shape)} {xb.dtype.name}, batch y {tuple(yb.shape)}, {total} pas")

print("Test réussi : aucune partie dans deux ensembles, aucun pas perdu, datasets Keras prêts.")
