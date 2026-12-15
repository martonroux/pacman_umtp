import sys
from decoupage import charger_parties, decouper_par_partie, resume

dossier = sys.argv[1] if len(sys.argv) > 1 else "parties"

X, y, groupes, fichiers = charger_parties(dossier)
print(f"{len(fichiers)} parties chargées, {len(y)} pas, X : {X.shape}, y : {y.shape}")

idx_train, idx_val, idx_test = decouper_par_partie(groupes)
resume(groupes, fichiers, idx_train, idx_val, idx_test)

idx_train2, idx_val2, idx_test2 = decouper_par_partie(groupes)
assert (idx_test == idx_test2).all(), "Le découpage change d'une exécution à l'autre"

print("Test réussi : aucune partie dans deux ensembles, aucun pas perdu, découpage reproductible.")
