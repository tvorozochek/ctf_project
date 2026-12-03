"""Карта влияния противника.

Для каждой свободной клетки вычисляется суммарное «давление» вражеских
агентов:

    I(c) = sum_i ( decay ^ d_i(c) ),

где ``d_i(c)`` -- число шагов от агента i до клетки c, ``decay`` --
коэффициент затухания. Значение попадает в стоимость прохода A*:

    cost(c) = base * (1 + w * I(c)),

что заставляет маршрут огибать зоны, контролируемые противником.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

from . import config
from .pathfinding import step_map

BIG = 10 ** 9


def compute_influence(
    cells: bytearray,
    width: int,
    height: int,
    sources: Iterable[int],
    decay: float = config.INFLUENCE_DECAY,
) -> List[float]:
    """Карта влияния от набора клеток-источников (обычно позиции врагов)."""
    sources = [s for s in sources if 0 <= s < len(cells) and not cells[s]]
    if not sources:
        return [0.0] * (width * height)

    steps = step_map(cells, width, height, sources)
    influence = [0.0] * (width * height)
    for idx, d in enumerate(steps):
        if d >= BIG or cells[idx]:
            continue
        influence[idx] = decay ** d
    return influence


def to_cost_map(
    influence: Sequence[float],
    weight: float = config.INFLUENCE_WEIGHT,
    extra: Sequence[float] | None = None,
) -> List[float]:
    """Перевести влияние в мультипликативные штрафы для A*."""
    cost = [weight * value for value in influence]
    if extra is not None:
        for idx, value in enumerate(extra):
            cost[idx] += value
    return cost


def occupied_penalty(
    width: int,
    height: int,
    cells: bytearray,
    positions: Iterable[int],
    penalty: float = config.ALLY_PENALTY,
) -> List[float]:
    """Штраф за клетки, занятые союзниками (режим penalty)."""
    penalty_map = [0.0] * (width * height)
    for idx in positions:
        if 0 <= idx < len(penalty_map) and not cells[idx]:
            penalty_map[idx] = penalty
    return penalty_map
