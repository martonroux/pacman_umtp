# Projet 34 · PACMAN : apprendre à jouer à Pac-Man en observant un expert

Projet HAI606I (L3 Informatique, Université de Montpellier, 2026–2027). L'objectif est d'entraîner un réseau de neurones à jouer à une version simplifiée de Pac-Man **par apprentissage par imitation**, à partir de parties jouées par un expert.

## Installation

Python 3.11 recommandé.

```bash
git clone https://github.com/martonroux/pacman_umtp.git
cd pacman_umtp
python3.11 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Lancer le jeu

```bash
python pacman_save.py
```

| Touche | Action |
|---|---|
| Flèches | Déplacer Pac-Man |
| P | Pause |
| N | Nouvelle partie |
| S | Sauvegarder la partie (en fin de partie) |
| Q | Quitter |

Les parties sauvegardées sont enregistrées dans `data/<joueur>/partie_*.npz`.

## Organisation du dépôt

```
pacman_umtp/
├── pacman_save.py      # jeu Mini Pac-Man avec sauvegarde des parties
├── requirements.txt    # dépendances Python
├── data/               # parties enregistrées (.npz) et dataset
├── docs/               # cahier des charges, documents de sprint
├── src/                # code principal
├── utils/              # fonctions utilitaires
├── models/             # stockage des checkpoints de modèles
└── notebook/           # notebooks (TP, exploration)
```

## Contribuer

- La branche `main` est protégée : on travaille sur une branche (`feature/...`, `docs/...`), puis on ouvre une Pull Request, qui doit être approuvée par un autre membre avant d'être fusionnée.
- Les messages de commit commencent par un préfixe : `feat:`, `fix:`, `docs:`, `data:`, `refactor:`.
- Le suivi des tâches se fait sur Jira, en sprints d'une semaine. Les identifiants des tasks Jira doivent être mentionnés dans les Pull Request.

## Équipe

- Membres : Marton Roux, Elias Ghodbane, Nicolas Velasco, Islam Mokrani
- Encadrant : Pascal Poncelet (Université de Montpellier / LIRMM)
