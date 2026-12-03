"""Сравнение алгоритмов поиска пути и способов распределения задач.

Скрипт используется в главе 3 для получения числовых данных:
    * число раскрытых узлов и время работы BFS / Дейкстры / A* /
      взвешенного A* на одинаковых парах «старт -- цель»;
    * расхождение жадного и точного назначения по стоимости.

Запуск:
    python benchmark.py --pairs 200 --seeds 5
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from typing import Dict, List

from ctf import config
from ctf.grid_map import GameMap
from ctf.pathfinding import astar, bfs, dijkstra
from ctf.tasks import assign_exact, assign_greedy, build_cost_matrix, Task


def random_pairs(cells, width, height, count, rng):
    free = [i for i, c in enumerate(cells) if c == config.CELL_FREE]
    pairs = []
    while len(pairs) < count:
        a, b = rng.choice(free), rng.choice(free)
        if a != b:
            pairs.append((a, b))
    return pairs


def run(seeds: int, pairs: int) -> Dict[str, List[float]]:
    rng = random.Random(2024)
    stats: Dict[str, Dict[str, List[float]]] = {
        name: {"expanded": [], "ms": [], "cost": []}
        for name in ("bfs", "dijkstra", "astar", "astar_w13")
    }
    gains: List[float] = []

    for seed in range(1, seeds + 1):
        game_map = GameMap.generate(config.WIDTH, config.HEIGHT, seed)
        cells, w, h = game_map.cells, game_map.width, game_map.height
        for start, goal in random_pairs(cells, w, h, pairs, rng):
            for name, fn in (
                ("bfs", lambda: bfs(cells, w, h, start, goal)),
                ("dijkstra", lambda: dijkstra(cells, w, h, start, goal)),
                ("astar", lambda: astar(cells, w, h, start, goal, 1.0)),
                ("astar_w13", lambda: astar(cells, w, h, start, goal,
                                            config.WEIGHTED_ASTAR_EPS)),
            ):
                t0 = time.perf_counter()
                cost, path, expanded = fn()
                elapsed = (time.perf_counter() - t0) * 1000.0
                if cost is None:
                    continue
                stats[name]["expanded"].append(expanded)
                stats[name]["ms"].append(elapsed)
                stats[name]["cost"].append(float(cost))

        # распределение задач: 5 агентов, 5 задач
        starts = [game_map.spawns[0][i] for i in range(config.TEAM_SIZE)]
        targets = [game_map.bases[1],
                   game_map.index(config.WIDTH - 6, 4),
                   game_map.index(config.WIDTH // 2, config.HEIGHT // 2),
                   game_map.index(config.WIDTH - 8, config.HEIGHT - 5),
                   game_map.bases[0]]
        tasks = [Task("attack", t) for t in targets]
        matrix = build_cost_matrix(cells, w, h, starts, tasks)
        _, _ = assign_greedy(matrix)
        greedy_total = assign_greedy(matrix)[0]
        exact_total = assign_exact(matrix)[0]
        if greedy_total > 0:
            gains.append((greedy_total - exact_total) / greedy_total * 100.0)

        print(f"seed={seed}: карта построена за {game_map.attempts} попыток, "
              f"препятствий {game_map.obstacle_ratio() * 100:.1f}%")

    return {"stats": stats, "gains": gains}


def report(data) -> None:
    stats = data["stats"]
    header = f"{'алгоритм':<12}{'узлов':>10}{'время, мс':>12}{'стоимость':>12}"
    print()
    print(header)
    print("-" * len(header))
    for name in ("bfs", "dijkstra", "astar", "astar_w13"):
        expanded = stats[name]["expanded"]
        ms = stats[name]["ms"]
        cost = stats[name]["cost"]
        if not expanded:
            continue
        print(f"{name:<12}{statistics.mean(expanded):>10.1f}"
              f"{statistics.mean(ms):>12.3f}{statistics.mean(cost):>12.2f}")

    baseline = statistics.mean(stats["dijkstra"]["expanded"] or [1])
    for name in ("astar", "astar_w13"):
        value = statistics.mean(stats[name]["expanded"] or [1])
        print(f"{name}: сокращение раскрытых узлов относительно Дейкстры "
              f"на {(1 - value / baseline) * 100:.1f}%")

    gains = data["gains"]
    if gains:
        print(f"\nжадное назначение дороже точного в среднем на "
              f"{statistics.mean(gains):.2f}% (максимум {max(gains):.2f}%)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнение алгоритмов")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=60)
    args = parser.parse_args()
    report(run(args.seeds, args.pairs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
