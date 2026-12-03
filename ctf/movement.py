"""Движение отряда: три режима разрешения конфликтов.

Режимы (``config.MOVEMENT_MODE``):
    independent -- каждый агент планирует маршрут независимо, столкновения
                   разрешаются только в момент шага (агент ждёт);
    penalty     -- к стоимости прохода добавляется штраф за клетки, занятые
                   союзниками, поэтому маршруты расходятся заранее;
    coop        -- кооперативный A* в пространстве-времени, агенты планируют
                   последовательно по приоритету и резервируют клетки.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

from . import config
from .coop_astar import ReservationTable, cooperative_astar
from .influence import occupied_penalty, to_cost_map
from .pathfinding import astar, expand_path, smooth_path


def plan_team_paths(
    cells: bytearray,
    width: int,
    height: int,
    ordered_agents: Sequence,
    mode: str,
    enemy_influence: Optional[Sequence[float]] = None,
    occupied: Optional[Iterable[int]] = None,
    kept: Sequence = (),
) -> Dict[int, List[int]]:
    """Построить маршруты для отряда.

    ``ordered_agents`` уже отсортирован по приоритету планирования.
    """
    paths: Dict[int, List[int]] = {}
    reservations = ReservationTable() if mode == "coop" else None
    occupied_set = set(occupied or ())

    # маршруты, которые агенты уже выполняют: они не пересчитываются,
    # но резервируют свои клетки, чтобы остальные их обходили
    for agent in kept:
        tail = agent.path[agent.path_pos + 1:]
        if not tail:
            continue
        paths[agent.id] = tail
        if reservations is not None:
            reservations.reserve(tail, agent.id)

    for agent in ordered_agents:
        if agent.target is None:
            continue

        if mode == "coop":
            cost_map = to_cost_map(enemy_influence) if enemy_influence else None
            path, _ = cooperative_astar(
                cells, width, height, agent.pos, agent.target,
                reservations, start_time=0,
                horizon=config.COOP_HORIZON, weight=1.0,
                cost_map=cost_map,
            )
            if path is None:
                # запасной вариант: независимый маршрут
                _, path, _ = astar(cells, width, height, agent.pos,
                                   agent.target, 1.0, cost_map)
            if path:
                reservations.reserve(path[:-1] if len(path) > 1 else path,
                                     agent.id)
                paths[agent.id] = path

        elif mode == "penalty":
            allies = [p for p in occupied_set if p != agent.pos]
            penalty = occupied_penalty(width, height, cells, allies)
            cost_map = to_cost_map(enemy_influence or [0.0] * (width * height),
                                   extra=penalty)
            _, path, _ = astar(cells, width, height, agent.pos, agent.target,
                               1.0, cost_map)
            if path:
                paths[agent.id] = expand_path(
                    width, smooth_path(cells, width, height, path))

        else:  # independent
            cost_map = to_cost_map(enemy_influence) if enemy_influence else None
            _, path, _ = astar(cells, width, height, agent.pos, agent.target,
                               1.0, cost_map)
            if path:
                paths[agent.id] = expand_path(
                    width, smooth_path(cells, width, height, path))

    return paths


def priority_key(agent) -> tuple:
    """Порядок планирования внутри отряда."""
    carrying_first = 0 if agent.carrying is not None else 1
    role_rank = {
        "attack": 0,
        "escort": 1,
        "intercept": 2,
        "flank": 3,
        "support": 4,
        "reserve": 5,
        "defend": 6,
    }.get(agent.role, 7)
    return (carrying_first, role_rank, agent.id)
