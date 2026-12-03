"""Распределение задач между агентами отряда.

Задача описывается целевой клеткой и типом. Стоимость назначения агента i
на задачу j -- длина маршрута (оценивается октальным расстоянием с поправкой
на отсутствие прямой видимости).

Сравниваются два способа:
    * жадный  -- перебор пар (агент, задача) по возрастанию стоимости, O(n^2 log n);
    * точный  -- полный перебор перестановок, O(n!), для пяти агентов это 120
                 вариантов, что позволяет использовать его как эталон.
"""

from __future__ import annotations

from itertools import permutations
from typing import List, Optional, Sequence, Tuple

from .pathfinding import has_line_of_sight, octile

BIG = 1e9


class Task:
    """Задача отряда: тип, целевая клетка, приоритет."""

    __slots__ = ("kind", "cell", "priority", "note")

    def __init__(self, kind: str, cell: int, priority: int = 0, note: str = "") -> None:
        self.kind = kind
        self.cell = cell
        self.priority = priority
        self.note = note

    def __repr__(self) -> str:  # pragma: no cover - отладочный вывод
        return f"Task({self.kind}, {self.cell}, p={self.priority})"


def estimate_cost(
    cells: bytearray,
    width: int,
    height: int,
    start: int,
    goal: int,
) -> float:
    """Быстрая оценка длины маршрута без полного поиска."""
    if start == goal:
        return 0.0
    base = octile(start, goal, width)
    if has_line_of_sight(cells, width, height, start, goal):
        return base
    return base * 1.12


def build_cost_matrix(
    cells: bytearray,
    width: int,
    height: int,
    starts: Sequence[int],
    tasks: Sequence[Task],
) -> List[List[float]]:
    matrix: List[List[float]] = []
    for start in starts:
        row: List[float] = []
        for task in tasks:
            row.append(estimate_cost(cells, width, height, start, task.cell))
        matrix.append(row)
    return matrix


def assign_greedy(matrix: Sequence[Sequence[float]]) -> Tuple[float, List[int]]:
    """Жадное назначение: каждый раз берётся самая дешёвая свободная пара."""
    n_agents = len(matrix)
    n_tasks = len(matrix[0]) if n_agents else 0
    pairs = sorted(
        (matrix[i][j], i, j)
        for i in range(n_agents)
        for j in range(n_tasks)
    )
    used_agents = set()
    used_tasks = set()
    assignment: List[int] = [-1] * n_agents
    total = 0.0

    for cost, i, j in pairs:
        if i in used_agents or j in used_tasks:
            continue
        used_agents.add(i)
        used_tasks.add(j)
        assignment[i] = j
        total += cost
        if len(used_agents) == min(n_agents, n_tasks):
            break
    return total, assignment


def assign_exact(matrix: Sequence[Sequence[float]]) -> Tuple[float, List[int]]:
    """Точное назначение полным перебором перестановок."""
    n_agents = len(matrix)
    n_tasks = len(matrix[0]) if n_agents else 0
    if n_agents == 0 or n_tasks == 0:
        return 0.0, []

    if n_agents <= n_tasks:
        best_total = BIG
        best_perm: Optional[Tuple[int, ...]] = None
        for perm in permutations(range(n_tasks), n_agents):
            total = 0.0
            for i, j in enumerate(perm):
                total += matrix[i][j]
                if total >= best_total:
                    break
            if total < best_total:
                best_total = total
                best_perm = perm
        if best_perm is None:
            return 0.0, [-1] * n_agents
        return best_total, list(best_perm)

    # обратный случай: задач меньше, чем агентов
    best_total = BIG
    best_perm = None
    for perm in permutations(range(n_agents), n_tasks):
        total = sum(matrix[perm[j]][j] for j in range(n_tasks))
        if total < best_total:
            best_total = total
            best_perm = perm
    assignment = [-1] * n_agents
    for j, i in enumerate(best_perm or ()):
        assignment[i] = j
    return best_total, assignment


def solve(
    matrix: Sequence[Sequence[float]],
    mode: str = "greedy",
) -> Tuple[float, List[int], str]:
    """Единая точка входа: возвращает (стоимость, назначение, метод)."""
    if not matrix:
        return 0.0, [], "none"
    if mode == "exact" and len(matrix) <= 6:
        total, assignment = assign_exact(matrix)
        return total, assignment, "exact"
    total, assignment = assign_greedy(matrix)
    return total, assignment, "greedy"
