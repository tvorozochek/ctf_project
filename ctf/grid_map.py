"""Модель карты: генерация, проверка связности, базовые запросы.

Карта хранится в одномерном ``bytearray`` длиной ``width * height``:
индекс клетки ``idx = y * width + x``. Такое представление даёт
компактное хранение (1 байт на клетку) и кэш-дружественный обход.

Генерация детерминирована: одинаковый ``seed`` даёт одинаковую карту,
что необходимо для воспроизводимости экспериментов главы 3.
"""

from __future__ import annotations

import random
from collections import deque
from typing import List, Sequence, Tuple

from . import config


class GameMap:
    """Карта поля вместе с точками старта команд."""

    __slots__ = ("width", "height", "cells", "seed", "bases", "spawns", "attempts")

    def __init__(
        self,
        width: int,
        height: int,
        cells: bytearray,
        seed: int,
        bases: Tuple[int, int],
        spawns: Tuple[List[int], List[int]],
        attempts: int = 1,
    ) -> None:
        self.width = width
        self.height = height
        self.cells = cells
        self.seed = seed
        self.bases = bases          # (клетка базы команды 0, клетка базы команды 1)
        self.spawns = spawns        # (список клеток старта, список клеток старта)
        self.attempts = attempts    # сколько попыток генерации потребовалось

    # -- базовые запросы ---------------------------------------------------

    def index(self, x: int, y: int) -> int:
        return y * self.width + x

    def coords(self, idx: int) -> Tuple[int, int]:
        return idx % self.width, idx // self.width

    def is_inside(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_wall(self, idx: int) -> bool:
        return self.cells[idx] == config.CELL_WALL

    def is_free(self, idx: int) -> bool:
        return self.cells[idx] == config.CELL_FREE

    def walkable(self, idx: int) -> bool:
        return 0 <= idx < len(self.cells) and self.cells[idx] == config.CELL_FREE

    def base_of(self, team: int) -> int:
        return self.bases[team]

    def obstacle_ratio(self) -> float:
        walls = sum(1 for c in self.cells if c == config.CELL_WALL)
        return walls / len(self.cells)

    # -- текстовое представление ------------------------------------------

    def to_ascii(self, agents: Sequence = (), flags: Sequence = ()) -> str:
        """Текстовое представление карты (для отладки и листингов)."""
        grid = [["#" if c == config.CELL_WALL else "." for c in self.cells]]
        grid = [grid[0][i * self.width:(i + 1) * self.width]
                for i in range(self.height)]

        for team, base in enumerate(self.bases):
            x, y = self.coords(base)
            grid[y][x] = str(team)

        for flag in flags:
            if flag.carrier is None:
                x, y = self.coords(flag.pos)
                grid[y][x] = "F" if flag.team == 0 else "f"

        for agent in agents:
            if not agent.alive:
                continue
            x, y = self.coords(agent.pos)
            grid[y][x] = "A" if agent.team == 0 else "B"

        return "\n".join("".join(row) for row in grid)

    def to_dict(self) -> dict:
        """Компактное описание карты для отправки в Unity."""
        return {
            "width": self.width,
            "height": self.height,
            "cells": "".join("1" if c else "0" for c in self.cells),
            "bases": list(self.bases),
            "seed": self.seed,
        }

    # -- генерация ---------------------------------------------------------

    @classmethod
    def generate(
        cls,
        width: int = config.WIDTH,
        height: int = config.HEIGHT,
        seed: int = 1,
        obstacle_ratio: float = config.OBSTACLE_RATIO,
        attempts: int = config.MAP_ATTEMPTS,
    ) -> "GameMap":
        """Сгенерировать карту с зеркальной симметрией и проверкой связности."""
        half = width // 2
        base_y = height // 2
        base0 = (2, base_y)
        base1 = (width - 3, base_y)

        rng = random.Random(seed)
        cells = bytearray(width * height)

        for attempt in range(1, attempts + 1):
            cells = bytearray(width * height)
            # пятна генерируются в левой половине и затем зеркалятся,
            # поэтому норма площади делится на два
            target = int(width * height * obstacle_ratio * 0.5)
            placed = 0
            guard = 0

            # пятна препятствий генерируются в левой половине
            while placed < target and guard < 4000:
                guard += 1
                cx = rng.randrange(3, max(4, half - 2))
                cy = rng.randrange(2, height - 2)
                radius = rng.randint(1, 3)
                blob: List[int] = []
                for y in range(max(1, cy - radius), min(height - 1, cy + radius + 1)):
                    for x in range(max(1, cx - radius), min(half, cx + radius + 1)):
                        if (x - cx) ** 2 + (y - cy) ** 2 > radius * radius:
                            continue
                        if rng.random() > 0.75:
                            continue
                        idx = y * width + x
                        if cells[idx] == config.CELL_WALL:
                            continue
                        blob.append(idx)

                if not blob:
                    continue
                for idx in blob:
                    cells[idx] = config.CELL_WALL
                placed += len(blob)

            # зеркальное отражение левой половины в правую
            for y in range(height):
                row = y * width
                for x in range(half):
                    cells[row + (width - 1 - x)] = cells[row + x]

            # зоны старта всегда свободны
            _clear_zone(cells, width, height, base0[0], base0[1], 4)
            _clear_zone(cells, width, height, base1[0], base1[1], 4)

            idx0 = base0[1] * width + base0[0]
            idx1 = base1[1] * width + base1[0]

            if _is_connected(cells, width, height, idx0, idx1):
                spawns = (
                    _spawn_cells(cells, width, height, base0, config.TEAM_SIZE),
                    _spawn_cells(cells, width, height, base1, config.TEAM_SIZE),
                )
                if all(len(s) >= config.TEAM_SIZE for s in spawns):
                    return cls(width, height, cells, seed, (idx0, idx1),
                               spawns, attempt)

        # страховочный вариант: сквозной коридор по центральной строке
        cells = bytearray(width * height)
        for x in range(width):
            cells[base_y * width + x] = config.CELL_FREE
        _clear_zone(cells, width, height, base0[0], base0[1], 4)
        _clear_zone(cells, width, height, base1[0], base1[1], 4)
        idx0 = base0[1] * width + base0[0]
        idx1 = base1[1] * width + base1[0]
        spawns = (
            _spawn_cells(cells, width, height, base0, config.TEAM_SIZE),
            _spawn_cells(cells, width, height, base1, config.TEAM_SIZE),
        )
        return cls(width, height, cells, seed, (idx0, idx1), spawns, attempts)


# ---------------------------------------------------------------------------
# вспомогательные функции генерации
# ---------------------------------------------------------------------------

def _clear_zone(cells: bytearray, width: int, height: int,
                cx: int, cy: int, radius: int) -> None:
    for y in range(max(0, cy - radius), min(height, cy + radius + 1)):
        for x in range(max(0, cx - radius), min(width, cx + radius + 1)):
            cells[y * width + x] = config.CELL_FREE


def _is_connected(cells: bytearray, width: int, height: int,
                  start: int, goal: int) -> bool:
    """Обход в ширину: проверка достижимости базы противника."""
    if cells[start] == config.CELL_WALL or cells[goal] == config.CELL_WALL:
        return False
    seen = bytearray(len(cells))
    seen[start] = 1
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            return True
        x, y = cur % width, cur // width
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0 or nx >= width or ny >= height:
                    continue
                nidx = ny * width + nx
                if seen[nidx] or cells[nidx] == config.CELL_WALL:
                    continue
                if dx and dy:
                    # запрет «срезания углов»
                    if cells[y * width + nx] == config.CELL_WALL:
                        continue
                    if cells[ny * width + x] == config.CELL_WALL:
                        continue
                seen[nidx] = 1
                queue.append(nidx)
    return False


def _spawn_cells(cells: bytearray, width: int, height: int,
                 base: Tuple[int, int], count: int) -> List[int]:
    """Свободные клетки рядом с базой, отсортированные по удалённости."""
    bx, by = base
    candidates: List[Tuple[int, int]] = []
    for y in range(max(0, by - 3), min(height, by + 4)):
        for x in range(max(0, bx - 3), min(width, bx + 4)):
            idx = y * width + x
            if cells[idx] != config.CELL_FREE:
                continue
            # клетка базы занята флагом: на неё никто не респавнится
            if x == bx and y == by:
                continue
            candidates.append((abs(x - bx) + abs(y - by), idx))
    candidates.sort()
    return [idx for _, idx in candidates[:count]]
