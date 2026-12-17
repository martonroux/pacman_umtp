"""Mini Pac-Man pour le TER d'apprentissage par imitation.

Version 2 : jeu humain avec sauvegarde des parties en .npz, sans IA.
Installation : python -m pip install pygame numpy
Exécution    : python pacman.py
"""

from collections import deque
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import math
import random
import re
import unicodedata

import numpy as np
import pygame


# Labyrinthe : # = mur, . = pastille, P = départ, G = fantôme.
# L'ensemble des couloirs est accessible depuis le départ de Pac-Man.
LEVEL = (
    "###############",
    "#P....#.......#",
    "#.##.#.#.###..#",
    "#....#...#....#",
    "###.###.#.#.###",
    "#...#...#.#...#",
    "#.###.###.###.#",
    "#.....G.......#",
    "#.###.###.###.#",
    "#...#...#.#...#",
    "###.#.#.#.###.#",
    "#...#.#...#...#",
    "#.###.###.#.#.#",
    "#......G......#",
    "###############",
)

# Constantes du jeu (une unité = une case de la grille).
UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)
DIRECTIONS = (UP, DOWN, LEFT, RIGHT)

TILE = 36
TOP = 80
BOTTOM = 60
WIDTH = len(LEVEL[0]) * TILE
HEIGHT = len(LEVEL) * TILE + TOP + BOTTOM
MOVE_EVERY_MS = 145                 # Délai entre deux déplacements de Pac-Man.
GHOST_MOVE_EVERY = 2                # Fantômes deux fois moins rapides.
GHOST_CHASE_PROBABILITY = 0.35      # Sinon, déplacement aléatoire.
STARTING_LIVES = 3
FPS = 60

BACKGROUND = (12, 16, 29)
BOARD_BG = (7, 11, 22)
WALL = (43, 74, 173)
WALL_EDGE = (82, 116, 245)
PELLET = (244, 216, 173)
YELLOW = (255, 215, 54)
WHITE = (244, 247, 255)
LIGHT = (175, 191, 220)
RED = (239, 82, 94)
PINK = (255, 138, 182)


class PacmanGame:
    """Logique du jeu, indépendante de l'interface graphique Pygame.

    Plus tard, on pourra utiliser step(action) pour jouer une partie avec
    un agent expert, puis enregistrer (état, action) pour les étudiants.
    """

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.rows = len(LEVEL)
        self.cols = len(LEVEL[0])
        assert all(len(row) == self.cols for row in LEVEL)

        self.walls = set()
        self.start_pellets = set()
        self.start_ghosts = []
        self.start_pacman = None

        for y, row in enumerate(LEVEL):
            for x, tile in enumerate(row):
                point = (x, y)
                if tile == "#":
                    self.walls.add(point)
                elif tile == ".":
                    self.start_pellets.add(point)
                elif tile == "P":
                    self.start_pacman = point
                elif tile == "G":
                    self.start_ghosts.append(point)

        assert self.start_pacman is not None and self.start_ghosts
        self.reset()

    def reset(self):
        """Nouvelle partie : score, pastilles et vies remis à zéro."""
        self.pacman = self.start_pacman
        self.ghosts = self.start_ghosts.copy()
        self.ghost_directions = [None] * len(self.ghosts)
        self.pellets = self.start_pellets.copy()
        self.score = 0
        self.lives = STARTING_LIVES
        self.steps = 0
        self.status = "playing"

    def can_move(self, position, direction):
        x = position[0] + direction[0]
        y = position[1] + direction[1]
        return (0 <= x < self.cols and 0 <= y < self.rows
                and (x, y) not in self.walls)

    def legal_actions(self, position=None):
        """Déplacements possibles depuis la position donnée."""
        if position is None:
            position = self.pacman
        return [d for d in DIRECTIONS if self.can_move(position, d)]

    def _distances_to_pacman(self):
        """Distances sur le labyrinthe (BFS), sans traverser les murs."""
        distances = {self.pacman: 0}
        queue = deque([self.pacman])
        while queue:
            position = queue.popleft()
            for direction in self.legal_actions(position):
                nxt = (position[0] + direction[0],
                       position[1] + direction[1])
                if nxt not in distances:
                    distances[nxt] = distances[position] + 1
                    queue.append(nxt)
        return distances

    def _move_ghosts(self):
        """Déplacements simples : aléatoires, avec poursuite occasionnelle."""
        distances = self._distances_to_pacman()
        new_positions = []
        new_directions = []

        for position, previous in zip(self.ghosts, self.ghost_directions):
            options = self.legal_actions(position)
            if not options:
                new_positions.append(position)
                new_directions.append(None)
                continue

            # Limite les demi-tours sans interdire de sortir d'une impasse.
            if previous is not None and len(options) > 1:
                reverse = (-previous[0], -previous[1])
                options = [d for d in options if d != reverse] or options

            if self.rng.random() < GHOST_CHASE_PROBABILITY:
                best_distance = min(
                    distances.get((position[0] + d[0], position[1] + d[1]),
                                  float("inf"))
                    for d in options
                )
                best = [d for d in options if distances.get(
                    (position[0] + d[0], position[1] + d[1]),
                    float("inf")) == best_distance]
                direction = self.rng.choice(best)
            else:
                direction = self.rng.choice(options)

            new_positions.append((position[0] + direction[0],
                                  position[1] + direction[1]))
            new_directions.append(direction)

        self.ghosts = new_positions
        self.ghost_directions = new_directions

    def _lose_life(self):
        self.lives -= 1
        if self.lives == 0:
            self.status = "lost"
        else:
            # Les pastilles déjà ramassées et le score sont conservés.
            self.pacman = self.start_pacman
            self.ghosts = self.start_ghosts.copy()
            self.ghost_directions = [None] * len(self.ghosts)

    def step(self, action=None):
        """Avance le jeu d'une étape.

        action : UP, DOWN, LEFT, RIGHT ou None (immobile).
        Retourne True si Pac-Man a perdu une vie à cette étape.
        """
        if self.status != "playing":
            return False
        if action is not None and action not in DIRECTIONS:
            raise ValueError(f"Action inconnue : {action}")

        previous_pacman = self.pacman
        previous_ghosts = self.ghosts.copy()
        self.steps += 1

        if action is not None and self.can_move(self.pacman, action):
            self.pacman = (self.pacman[0] + action[0],
                           self.pacman[1] + action[1])

        # Collision immédiate lorsque Pac-Man entre sur un fantôme.
        if self.pacman in previous_ghosts:
            self._lose_life()
            return True

        if self.pacman in self.pellets:
            self.pellets.remove(self.pacman)
            self.score += 10

        if self.steps % GHOST_MOVE_EVERY == 0:
            self._move_ghosts()

        # Collision sur la même case ou échange de positions.
        collision = any(
            ghost == self.pacman or
            (ghost == previous_pacman and old_ghost == self.pacman)
            for ghost, old_ghost in zip(self.ghosts, previous_ghosts)
        )
        if collision:
            self._lose_life()
            return True

        if not self.pellets:
            self.status = "won"
        return False


# Codage des actions enregistré pour l'apprentissage par imitation.
# 0 = haut, 1 = bas, 2 = gauche, 3 = droite, 4 = immobile.
ACTION_TO_ID = {UP: 0, DOWN: 1, LEFT: 2, RIGHT: 3, None: 4}


def encode_state(game):
    """État (4, 15, 15) : murs, pastilles, Pac-Man, fantômes."""
    state = np.zeros((4, game.rows, game.cols), dtype=np.uint8)
    for x, y in game.walls:
        state[0, y, x] = 1
    for x, y in game.pellets:
        state[1, y, x] = 1
    x, y = game.pacman
    state[2, y, x] = 1
    for x, y in game.ghosts:
        state[3, y, x] = 1
    return state


def player_directory_name(name):
    """Nom de dossier lisible et sans caractères problématiques."""
    normalized = unicodedata.normalize("NFKD", name)
    normalized = normalized.encode("ascii", errors="ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", normalized).strip("_").lower() or "joueur"


def save_episode(name, game, states, actions, life_lost):
    """Sauvegarde une partie terminée, sans écraser d'anciennes parties."""
    if game.status not in ("won", "lost"):
        raise ValueError("La partie doit être terminée avant d'être sauvegardée.")
    if len(states) != len(actions) + 1 or len(life_lost) != len(actions):
        raise ValueError("Incohérence entre états, actions et pertes de vie.")

    folder = Path(__file__).resolve().parent / "data" / player_directory_name(name)
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = folder / f"partie_{timestamp}_{uuid4().hex[:8]}.npz"

    np.savez_compressed(
        filename,
        states=np.stack(states),                # (T+1, 4, 15, 15), uint8
        actions=np.asarray(actions, dtype=np.uint8),  # (T,), 0..4
        life_lost=np.asarray(life_lost, dtype=np.bool_),
        player=np.asarray(name),
        result=np.asarray(game.status),        # "won" ou "lost"
        score=np.int32(game.score),
        lives=np.int32(game.lives),
        steps=np.int32(game.steps),
    )
    print(f"Partie sauvegardée : {filename}")
    print(f"  {len(actions)} actions | score {game.score} | résultat {game.status}")
    return filename


def draw_text(surface, font, message, center, color=WHITE):
    rendered = font.render(message, True, color)
    surface.blit(rendered, rendered.get_rect(center=center))


def draw_pacman(surface, cell, direction):
    cx = cell[0] * TILE + TILE // 2
    cy = TOP + cell[1] * TILE + TILE // 2
    radius = TILE // 2 - 5
    pygame.draw.circle(surface, YELLOW, (cx, cy), radius)

    # Bouche orientée dans la direction du déplacement.
    if direction is not None:
        angle = {RIGHT: 0, DOWN: math.pi / 2,
                 LEFT: math.pi, UP: -math.pi / 2}[direction]
        opening = 0.24 + 0.19 * abs(math.sin(pygame.time.get_ticks() / 105))
        edge1 = (cx + radius * math.cos(angle - opening),
                 cy + radius * math.sin(angle - opening))
        edge2 = (cx + radius * math.cos(angle + opening),
                 cy + radius * math.sin(angle + opening))
        pygame.draw.polygon(surface, BOARD_BG, [(cx, cy), edge1, edge2])


def draw_ghost(surface, cell, color):
    cx = cell[0] * TILE + TILE // 2
    cy = TOP + cell[1] * TILE + TILE // 2
    r = TILE // 2 - 6

    pygame.draw.circle(surface, color, (cx, cy - 3), r)
    pygame.draw.rect(surface, color, (cx - r, cy - 3, 2 * r, r + 8))
    for dx in (-r + 3, 0, r - 3):
        pygame.draw.circle(surface, color, (cx + dx, cy + r - 1), 5)

    for dx in (-5, 5):
        pygame.draw.circle(surface, WHITE, (cx + dx, cy - 5), 4)
        pygame.draw.circle(surface, (20, 34, 89), (cx + dx + 1, cy - 4), 2)


def draw_board(surface, game, font_small, facing):
    surface.fill(BACKGROUND)
    draw_text(surface, font_small,
              f"SCORE : {game.score}    VIES : {game.lives}    "
              f"PASTILLES : {len(game.pellets)}",
              (WIDTH // 2, TOP // 2))
    pygame.draw.rect(surface, BOARD_BG,
                     (0, TOP, WIDTH, game.rows * TILE))

    for x, y in game.walls:
        rect = pygame.Rect(x * TILE + 2, TOP + y * TILE + 2,
                           TILE - 4, TILE - 4)
        pygame.draw.rect(surface, WALL, rect, border_radius=6)
        pygame.draw.rect(surface, WALL_EDGE, rect, width=2, border_radius=6)

    for x, y in game.pellets:
        pygame.draw.circle(surface, PELLET,
                           (x * TILE + TILE // 2,
                            TOP + y * TILE + TILE // 2), 3)

    draw_pacman(surface, game.pacman, facing)
    for i, position in enumerate(game.ghosts):
        draw_ghost(surface, position, (RED, PINK)[i % 2])

    draw_text(surface, font_small,
              "Flèches : déplacer     |     P : pause",
              (WIDTH // 2, HEIGHT - 39), LIGHT)
    draw_text(surface, font_small,
              "N : recommencer     |     Q : quitter",
              (WIDTH // 2, HEIGHT - 17), LIGHT)


def overlay(surface, title_font, body_font, title, lines):
    veil = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    veil.fill((4, 8, 22, 218))
    surface.blit(veil, (0, 0))

    middle = HEIGHT // 2 - 40
    draw_text(surface, title_font, title, (WIDTH // 2, middle), YELLOW)
    for index, line in enumerate(lines):
        draw_text(surface, body_font, line,
                  (WIDTH // 2, middle + 68 + index * 36))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Mini Pac-Man — TER apprentissage par imitation")
    title_font = pygame.font.SysFont("Arial", 35, bold=True)
    body_font = pygame.font.SysFont("Arial", 21)
    small_font = pygame.font.SysFont("Arial", 15)
    clock = pygame.time.Clock()

    game = PacmanGame()
    screen_mode = "menu"  # menu, playing, paused, won, lost, name_input
    current_direction = None
    requested_direction = None
    next_step_at = 0
    running = True

    # Une partie = une séquence de T actions et T+1 états.
    states = []
    actions = []
    life_lost = []
    saved_current_episode = False
    player_name = None        # Demandé seulement à la première sauvegarde.
    name_buffer = ""
    save_feedback = ""

    key_to_direction = {
        pygame.K_UP: UP, pygame.K_DOWN: DOWN,
        pygame.K_LEFT: LEFT, pygame.K_RIGHT: RIGHT,
    }

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if screen_mode == "name_input":
                    # En saisie du nom, les lettres N, S, Q sont du texte.
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        name = name_buffer.strip()
                        if name:
                            try:
                                save_episode(name, game, states, actions, life_lost)
                            except (OSError, ValueError) as exc:
                                save_feedback = f"Erreur de sauvegarde : {exc}"
                                screen_mode = game.status
                            else:
                                player_name = name
                                saved_current_episode = True
                                save_feedback = "Partie sauvegardée !"
                                screen_mode = game.status
                    elif event.key == pygame.K_BACKSPACE:
                        name_buffer = name_buffer[:-1]
                    elif event.key == pygame.K_ESCAPE:
                        screen_mode = game.status
                    elif event.unicode.isprintable() and len(name_buffer) < 24:
                        name_buffer += event.unicode
                    continue

                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_n:
                    game.reset()
                    current_direction = None
                    requested_direction = None
                    next_step_at = pygame.time.get_ticks() + MOVE_EVERY_MS
                    states = [encode_state(game)]
                    actions = []
                    life_lost = []
                    saved_current_episode = False
                    save_feedback = ""
                    screen_mode = "playing"
                elif (event.key == pygame.K_s
                        and screen_mode in ("won", "lost")
                        and not saved_current_episode):
                    if player_name is not None:
                        try:
                            save_episode(player_name, game, states, actions, life_lost)
                        except (OSError, ValueError) as exc:
                            save_feedback = f"Erreur de sauvegarde : {exc}"
                        else:
                            saved_current_episode = True
                            save_feedback = "Partie sauvegardée !"
                    else:
                        name_buffer = ""
                        screen_mode = "name_input"
                elif event.key == pygame.K_p:
                    if screen_mode == "playing":
                        screen_mode = "paused"
                    elif screen_mode == "paused":
                        screen_mode = "playing"
                        next_step_at = pygame.time.get_ticks() + MOVE_EVERY_MS
                elif screen_mode == "playing" and event.key in key_to_direction:
                    requested_direction = key_to_direction[event.key]

        if not running:
            break

        if screen_mode == "playing":
            now = pygame.time.get_ticks()
            if now >= next_step_at:
                # Anticiper un virage : la dernière flèche choisie est mémorisée.
                if (requested_direction is not None
                        and game.can_move(game.pacman, requested_direction)):
                    current_direction = requested_direction
                    requested_direction = None

                if (current_direction is not None
                        and not game.can_move(game.pacman, current_direction)):
                    current_direction = None

                # Important : on note l'état AVANT chaque action, puis le suivant.
                actions.append(ACTION_TO_ID[current_direction])
                lost_life_this_step = game.step(current_direction)
                life_lost.append(lost_life_this_step)
                states.append(encode_state(game))
                next_step_at = now + MOVE_EVERY_MS

                if lost_life_this_step:
                    current_direction = None
                    requested_direction = None
                    next_step_at = now + 400

                if game.status in ("won", "lost"):
                    screen_mode = game.status

        draw_board(screen, game, small_font, current_direction)

        if screen_mode == "menu":
            overlay(screen, title_font, body_font, "MINI PAC-MAN", [
                "N : Nouvelle partie",
                "Q : Quitter",
                "Flèches : déplacer Pac-Man",
                "Ramassez les pastilles et évitez les fantômes !",
            ])
        elif screen_mode == "paused":
            overlay(screen, title_font, body_font, "PAUSE", [
                "P : Reprendre", "N : Nouvelle partie", "Q : Quitter",
            ])
        elif screen_mode in ("won", "lost"):
            title = "BRAVO, GAGNÉ !" if screen_mode == "won" else "PARTIE TERMINÉE"
            lines = [f"Score : {game.score}"]
            if save_feedback:
                lines.append(save_feedback[:52])
            if not saved_current_episode:
                lines.append("S : Sauvegarder la partie")
            lines.extend(["N : Nouvelle partie", "Q : Quitter"])
            overlay(screen, title_font, body_font, title, lines)
        elif screen_mode == "name_input":
            overlay(screen, title_font, body_font, "SAUVEGARDE", [
                "Nom du joueur :",
                name_buffer + "_",
                "Entrée : enregistrer      Échap : annuler",
            ])

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
