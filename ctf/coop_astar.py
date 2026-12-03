"""Кооперативный A* в пространстве-времени (x, y, t).

Метод применяется, когда несколько агентов одного отряда движутся в одну
сторону и независимые маршруты пересекаются. Планирование выполняется
последовательно в порядке приоритета: сначала ведущий (или носитель флага),
затем ведомые. Каждый следующий агент видит уже зарезервированные клетки
и переходы и обходит их.

Резервирование двух видов:
    * ``cell_res`` -- клетка занята агентом в момент времени t;
    * ``edge_res`` -- агент переходит a -> b в момент t (запрет обмена местами).

Время здесь дискретно и совпадает с «шагами» агентов, а не с тиками
симуляции: один шаг = переход в соседнюю клетку.
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Sequence, Tuple

from . import config
from .pathfinding import INF, neighbors, octile


class ReservationTable:
    """Таблица резервирования клеток и переходов."""

    __slots__ = ("cells", "edges")

    def __init__(self) -> None:
        self.cells: Dict[Tuple[int, int], int] = {}
        self.edges: Dict[Tuple[int, int, int], int] = {}

    def reserve(self, path: Sequence[int], agent_id: int,
                start_time: int = 0) -> None:
        for offset, idx in enumerate(path):
            self.cells[(idx, start_time + offset)] = agent_id
            if offset > 0:
                prev = path[offset - 1]
                self.edges[(prev, idx, start_time + offset)] = agent_id

    def blocked(self, idx: int, t: int) -> bool:
        return (idx, t) in self.cells

    def swap_forbidden(self, a: int, b: int, t: int) -> bool:
        return (b, a, t) in self.edges

    def clear(self) -> None:
        self.cells.clear()
        self.edges.clear()


def cooperative_astar(
    cells: bytearray,
    width: int,
    height: int,
    start: int,
    goal: int,
    reservations: ReservationTable,
    start_time: int = 0,
    horizon: int = config.COOP_HORIZON,
    weight: float = 1.0,
    cost_map: Optional[Sequence[float]] = None,
) -> Tuple[Optional[List[int]], int]:
    """Планирование с учётом зарезервированных клеток.

    Возвращает (путь, число раскрытых состояний). Путь может содержать
    повторяющиеся клетки -- это ожидание на месте.
    """
    if start == goal:
        return [start], 0
    if cells[start] or cells[goal]:
        return None, 0

    h0 = octile(start, goal, width)
    heap: List[Tuple[float, float, int, int]] = [(weight * h0, h0, start, start_time)]
    g: Dict[Tuple[int, int], float] = {(start, start_time): 0.0}
    came: Dict[Tuple[int, int], Tuple[int, int]] = {}
    closed = set()
    expanded = 0

    while heap:
        _, _, cur, t = heapq.heappop(heap)
        state = (cur, t)
        if state in closed:
            continue
        closed.add(state)
        expanded += 1

        if cur == goal:
            return _restore(came, (start, start_time), state), expanded

        if t - start_time >= horizon:
            continue

        nt = t + 1
        base = g[state]

        # вариант «ждать на месте»
        options: List[Tuple[int, float]] = [(cur, 1.0)]
        for nxt, step in neighbors(cells, width, height, cur):
            options.append((nxt, step))

        for nxt, step in options:
            if reservations.blocked(nxt, nt):
                continue
            if nxt != cur and reservations.swap_forbidden(cur, nxt, nt):
                continue
            factor = 1.0 + (cost_map[nxt] if cost_map is not None else 0.0)
            ng = base + step * factor
            nstate = (nxt, nt)
            if ng < g.get(nstate, INF) - 1e-9:
                g[nstate] = ng
                came[nstate] = state
                hn = octile(nxt, goal, width)
                heapq.heappush(heap, (ng + weight * hn, hn, nxt, nt))

    return None, expanded


def _restore(came: Dict[Tuple[int, int], Tuple[int, int]],
             start_state: Tuple[int, int],
             goal_state: Tuple[int, int]) -> List[int]:
    path = [goal_state[0]]
    state = goal_state
    while state != start_state:
        state = came[state]
        path.append(state[0])
    path.reverse()

    # Повторяющиеся клетки -- это «ожидание на месте». Их НЕЛЬЗЯ сжимать:
    # именно они согласуют маршрут с таблицей резервирования.
    return path
