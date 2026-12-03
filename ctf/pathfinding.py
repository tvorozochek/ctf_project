"""Алгоритмы поиска пути на сетке 8-связности.

Реализованы:
    * ``bfs``             -- поиск в ширину (эталон по числу шагов);
    * ``dijkstra``        -- Дейкстра на сетке с весами 1 и sqrt(2);
    * ``astar``           -- A* с октальной эвристикой и взвешиванием;
    * ``distance_map``    -- карта расстояний от множества источников;
    * ``step_map``        -- карта числа шагов (для карты влияния);
    * ``line_cells`` /
      ``has_line_of_sight`` /
      ``smooth_path``     -- сглаживание маршрута.

Все очереди с приоритетом используют кортеж ``(f, h, idx)``, поэтому
при равных ``f`` и ``h`` порядок разрешается индексом клетки. Это делает
результат детерминированным при повторных запусках.
"""

from __future__ import annotations

import heapq
from collections import deque
from math import sqrt
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SQRT2 = sqrt(2.0)
INF = float("inf")

# (dx, dy, стоимость перехода)
DIRECTIONS: Tuple[Tuple[int, int, float], ...] = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2),
)


# ---------------------------------------------------------------------------
# окрестность
# ---------------------------------------------------------------------------

def neighbors(cells: bytearray, width: int, height: int,
              idx: int) -> List[Tuple[int, float]]:
    """Свободные соседи клетки с учётом запрета срезания углов."""
    x, y = idx % width, idx // width
    row = y * width
    result: List[Tuple[int, float]] = []
    for dx, dy, cost in DIRECTIONS:
        nx, ny = x + dx, y + dy
        if nx < 0 or ny < 0 or nx >= width or ny >= height:
            continue
        nidx = ny * width + nx
        if cells[nidx]:
            continue
        if dx and dy:
            if cells[row + nx] or cells[ny * width + x]:
                continue
        result.append((nidx, cost))
    return result


def octile(a: int, b: int, width: int) -> float:
    """Октальная эвристика: длина ломаной по 8 направлениям."""
    ax, ay = a % width, a // width
    bx, by = b % width, b // width
    dx = abs(ax - bx)
    dy = abs(ay - by)
    return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)


# ---------------------------------------------------------------------------
# восстановление пути
# ---------------------------------------------------------------------------

def _restore(came: Dict[int, int], start: int, goal: int) -> List[int]:
    path = [goal]
    cur = goal
    while cur != start:
        cur = came[cur]
        path.append(cur)
    path.reverse()
    return path


# ---------------------------------------------------------------------------
# поиск в ширину
# ---------------------------------------------------------------------------

def bfs(cells: bytearray, width: int, height: int,
        start: int, goal: int) -> Tuple[Optional[int], List[int], int]:
    """BFS по числу переходов. Возвращает (шаги, путь, раскрыто узлов)."""
    if start == goal:
        return 0, [start], 0
    if cells[start] or cells[goal]:
        return None, [], 0

    seen = bytearray(len(cells))
    seen[start] = 1
    came: Dict[int, int] = {}
    queue = deque([start])
    expanded = 0

    while queue:
        cur = queue.popleft()
        expanded += 1
        for nxt, _ in neighbors(cells, width, height, cur):
            if seen[nxt]:
                continue
            seen[nxt] = 1
            came[nxt] = cur
            if nxt == goal:
                path = _restore(came, start, goal)
                return len(path) - 1, path, expanded
            queue.append(nxt)
    return None, [], expanded


# ---------------------------------------------------------------------------
# Дейкстра
# ---------------------------------------------------------------------------

def dijkstra(cells: bytearray, width: int, height: int,
             start: int, goal: int) -> Tuple[Optional[float], List[int], int]:
    """Дейкстра без эвристики. Возвращает (стоимость, путь, раскрыто узлов)."""
    if start == goal:
        return 0.0, [start], 0
    if cells[start] or cells[goal]:
        return None, [], 0

    dist: Dict[int, float] = {start: 0.0}
    came: Dict[int, int] = {}
    heap: List[Tuple[float, int, int]] = [(0.0, 0, start)]
    closed = bytearray(len(cells))
    expanded = 0

    while heap:
        d, _, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        closed[cur] = 1
        expanded += 1
        if cur == goal:
            return d, _restore(came, start, goal), expanded
        for nxt, step in neighbors(cells, width, height, cur):
            if closed[nxt]:
                continue
            nd = d + step
            if nd < dist.get(nxt, INF) - 1e-9:
                dist[nxt] = nd
                came[nxt] = cur
                heapq.heappush(heap, (nd, 0, nxt))
    return None, [], expanded


# ---------------------------------------------------------------------------
# A*
# ---------------------------------------------------------------------------

def astar(
    cells: bytearray,
    width: int,
    height: int,
    start: int,
    goal: int,
    weight: float = 1.0,
    cost_map: Optional[Sequence[float]] = None,
) -> Tuple[Optional[float], List[int], int]:
    """A* с октальной эвристикой.

    ``weight`` > 1 даёт взвешенный A* (быстрее, но путь может быть длиннее).
    ``cost_map`` задаёт мультипликативный штраф за вход в клетку
    (карта влияния противника, занятые союзниками клетки).
    """
    if start == goal:
        return 0.0, [start], 0
    if cells[start] or cells[goal]:
        return None, [], 0

    h0 = octile(start, goal, width)
    heap: List[Tuple[float, float, int]] = [(weight * h0, h0, start)]
    came: Dict[int, int] = {}
    g: Dict[int, float] = {start: 0.0}
    closed = bytearray(len(cells))
    expanded = 0

    while heap:
        _, _, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        closed[cur] = 1
        expanded += 1
        if cur == goal:
            return g[cur], _restore(came, start, goal), expanded

        base = g[cur]
        for nxt, step in neighbors(cells, width, height, cur):
            if closed[nxt]:
                continue
            factor = 1.0 + (cost_map[nxt] if cost_map is not None else 0.0)
            ng = base + step * factor
            if ng < g.get(nxt, INF) - 1e-9:
                g[nxt] = ng
                came[nxt] = cur
                hn = octile(nxt, goal, width)
                heapq.heappush(heap, (ng + weight * hn, hn, nxt))

    return None, [], expanded


# ---------------------------------------------------------------------------
# карты расстояний
# ---------------------------------------------------------------------------

def distance_map(
    cells: bytearray,
    width: int,
    height: int,
    sources: Iterable[int],
    cost_map: Optional[Sequence[float]] = None,
) -> List[float]:
    """Дистанции от множества источников (Дейкстра по всей сетке)."""
    dist = [INF] * (width * height)
    heap: List[Tuple[float, int]] = []
    for src in sources:
        if 0 <= src < len(cells) and not cells[src]:
            dist[src] = 0.0
            heap.append((0.0, src))
    heapq.heapify(heap)

    while heap:
        d, cur = heapq.heappop(heap)
        if d > dist[cur] + 1e-9:
            continue
        for nxt, step in neighbors(cells, width, height, cur):
            factor = 1.0 + (cost_map[nxt] if cost_map is not None else 0.0)
            nd = d + step * factor
            if nd < dist[nxt] - 1e-9:
                dist[nxt] = nd
                heapq.heappush(heap, (nd, nxt))
    return dist


def step_map(cells: bytearray, width: int, height: int,
             sources: Iterable[int]) -> List[int]:
    """Число переходов от ближайшего источника (BFS по 8 направлениям)."""
    BIG = 10 ** 9
    dist = [BIG] * (width * height)
    queue = deque()
    for src in sources:
        if 0 <= src < len(cells) and not cells[src]:
            dist[src] = 0
            queue.append(src)
    while queue:
        cur = queue.popleft()
        for nxt, _ in neighbors(cells, width, height, cur):
            if dist[nxt] > dist[cur] + 1:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return dist


# ---------------------------------------------------------------------------
# сглаживание маршрута
# ---------------------------------------------------------------------------

def line_cells(a: int, b: int, width: int) -> List[int]:
    """Клетки, которые пересекает отрезок a->b (суперпокрытие)."""
    x0, y0 = a % width, a // width
    x1, y1 = b % width, b // width
    dx, dy = x1 - x0, y1 - y0
    nx, ny = abs(dx), abs(dy)
    sx = 1 if dx > 0 else (-1 if dx < 0 else 0)
    sy = 1 if dy > 0 else (-1 if dy < 0 else 0)

    x, y = x0, y0
    out = [y * width + x]
    ix = iy = 0
    while ix < nx or iy < ny:
        if sy == 0:
            x += sx
            ix += 1
        elif sx == 0:
            y += sy
            iy += 1
        elif (ix + 0.5) / nx < (iy + 0.5) / ny:
            x += sx
            ix += 1
        elif (ix + 0.5) / nx > (iy + 0.5) / ny:
            y += sy
            iy += 1
        else:
            x += sx
            y += sy
            ix += 1
            iy += 1
        out.append(y * width + x)
    return out


def has_line_of_sight(cells: bytearray, width: int, height: int,
                      a: int, b: int) -> bool:
    """Прямая видимость: все клетки отрезка свободны, углы не срезаются."""
    prev: Optional[int] = None
    for idx in line_cells(a, b, width):
        if cells[idx]:
            return False
        if prev is not None:
            px, py = prev % width, prev // width
            cx, cy = idx % width, idx // width
            if px != cx and py != cy:
                if cells[py * width + cx] or cells[cy * width + px]:
                    return False
        prev = idx
    return True


def smooth_path(cells: bytearray, width: int, height: int,
                path: Sequence[int]) -> List[int]:
    """Убрать промежуточные точки, если между ними есть прямая видимость."""
    if len(path) <= 2:
        return list(path)
    result = [path[0]]
    anchor = 0
    for i in range(2, len(path)):
        if not has_line_of_sight(cells, width, height, path[anchor], path[i]):
            result.append(path[i - 1])
            anchor = i - 1
    result.append(path[-1])
    return result


def expand_path(width: int, waypoints: Sequence[int]) -> List[int]:
    """Развернуть сглаженный маршрут набор смежных клеток.

    Функция ``smooth_path`` оставляет только угловые точки, поэтому перед выдачей агенту
    маршрут раскладывается обратно по Брезенхему: агент всегда шагает в соседнюю
    клетку и не «перепрыгивает» срезанные участки.
    """
    if not waypoints:
        return []
    out: List[int] = [waypoints[0]]
    for a, b in zip(waypoints, waypoints[1:]):
        out.extend(line_cells(a, b, width)[1:])
    return out
