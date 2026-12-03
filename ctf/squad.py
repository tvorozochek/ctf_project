"""Логика отряда: постановка задач, распределение, планирование маршрутов.

Схема работы отряда повторяет рисунок 4 главы 2:
    1) формируется список задач (перехват, атака флага, сопровождение,
       обход, охрана базы);
    2) строится матрица стоимостей «агент x задача»;
    3) задачи распределяются жадно или точно;
    4) маршруты строятся выбранным режимом движения
       (independent / penalty / coop).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from . import config
from . import tasks as task_mod
from .movement import plan_team_paths, priority_key
from .pathfinding import astar
from .tasks import Task


class Squad:
    def __init__(
        self,
        team: int,
        movement_mode: str = config.MOVEMENT_MODE,
        assignment_mode: str = config.ASSIGNMENT_MODE,
    ) -> None:
        self.team = team
        self.movement_mode = movement_mode
        self.assignment_mode = assignment_mode
        self.last_method = "greedy"
        self.last_total = 0.0
        self.last_roles: Dict[int, str] = {}
        self.failures = 0
        # для какого target уже построен маршрут: агенты с актуальным
        # маршрутом не перепланируются на каждом цикле
        self._planned: Dict[int, int] = {}

    # -- построение задач --------------------------------------------------

    def build_tasks(self, game, member_count: int = 5) -> List[Task]:
        """Построить список задач на весь отряд.

        ``member_count`` -- сколько агентов нужно занять работой. Первые пять
        задач повторяют базовый рисунок из главы 2, остальные добирают отряд
        поддержкой, второй волной и резервом -- чтобы без дела не стоял никто.
        """
        enemy_team = 1 - self.team
        own_flag = game.flags[self.team]
        enemy_flag = game.flags[enemy_team]
        own_base = game.map.bases[self.team]
        enemy_base = game.map.bases[enemy_team]
        # направление «вперёд» по оси X: у команды 0 это +1, у команды 1 это -1
        direction = 1 if self.team == 0 else -1

        bx, by = own_base % game.width, own_base // game.width
        ex, ey = enemy_base % game.width, enemy_base // game.width
        mid = ((by + ey) // 2) * game.width + (bx + ex) // 2

        tasks: List[Task] = []
        used = set()
        # на клетку своего флага никто не встаёт: иначе она навсегда занята
        # и атакующий не может подойти на расстояние подбора
        used.add(own_base)

        def anchor(kind: str, cell: int, note: str, radius: int = 10) -> None:
            """Свободная клетка около якоря, не занятая другой задачей."""
            chosen = None
            for r in range(0, radius + 1):
                for idx in ([cell] if r == 0 else game._ring(cell, r)):
                    if idx in used or not game.map.is_free(idx):
                        continue
                    chosen = idx
                    break
                if chosen is not None:
                    break
            if chosen is None:
                return
            used.add(chosen)
            tasks.append(Task(kind, chosen, len(tasks), note))

        # 1. Перехват носителя своего флага либо основной атакующий
        if own_flag.carrier is not None and own_flag.carrier in game.by_id:
            anchor("intercept", game.by_id[own_flag.carrier].pos,
                   "перехват носителя своего флага")
        else:
            anchor("attack", enemy_flag.pos, "основной атакующий")

        # 2 и 3. Захват флага противника либо двойное сопровождение носителя
        if enemy_flag.carrier is None:
            anchor("attack", _offset_cell(game, enemy_base, -2 * direction, 4),
                   "второй атакующий")
            anchor("attack", _offset_cell(game, enemy_base, -3 * direction, -5),
                   "подстраховка штурма")
        else:
            carrier = game.by_id.get(enemy_flag.carrier)
            cell = carrier.pos if carrier is not None else enemy_flag.home
            anchor("escort", _offset_cell(game, cell, -2 * direction, 0),
                   "сопровождение носителя")
            anchor("escort", _offset_cell(game, cell, 0, 2), "прикрытие с фланга")

        # 4. Обход с фланга либо второе прикрытие
        if enemy_flag.carrier is None:
            anchor("flank", _offset_cell(game, enemy_base, -4 * direction, -4),
                   "фланговый обход")
        else:
            anchor("escort", enemy_flag.pos, "прикрытие")

        # 5. Охрана своей базы
        anchor("defend", _offset_cell(game, own_base, 2 * direction, -2),
               "охрана базы")

        if member_count <= len(tasks):
            return tasks

        # --- расширение списка до размера отряда -----------------------------
        # 6-9. Вторая волна на флаг противника
        for _ in range(2):
            anchor("attack", enemy_flag.pos, "вторая волна")
        for _ in range(2):
            anchor("flank", _offset_cell(game, enemy_base, -3 * direction, 3),
                   "обход с фланга")

        # 10-13. Поддержка на средней линии
        for dy in (-6, -2, 2, 6):
            anchor("support", _offset_cell(game, mid, 0, dy), "поддержка на рубеже")

        # 14-15. Прикрытие переправы
        for dy in (-3, 3):
            anchor("support", _offset_cell(game, mid, 2 * direction, dy),
                   "прикрытие переправы")

        # 16-17. Дополнительная охрана базы
        for dy in (2, -2):
            anchor("defend", _offset_cell(game, own_base, 2 * direction, dy),
                   "охрана базы")

        # 18-19. Резерв у базы
        for dy in (3, -3):
            anchor("reserve", _offset_cell(game, own_base, 3 * direction, dy),
                   "резерв")

        # добираем задачи, если отряд больше двадцати
        guard = 0
        while len(tasks) < member_count and guard < member_count * 6:
            guard += 1
            anchor("support", mid, "резерв поддержки")

        return tasks

    def _adjust_target(self, game, agent, enemy_flag) -> None:
        """Уточнить цель после выхода на промежуточный рубеж.

        Агент, дошедший до своей клетки-рубежа, не должен замирать до конца
        матча: штурмовые и поддерживающие роли переводятся на флаг противника,
        а охрана остаётся у базы, пока свой флаг не унесли.
        """
        if agent.target is None:
            return

        own_flag = game.flags[self.team]

        if agent.role == "defend":
            if own_flag.carrier is not None:
                intruder = game.by_id.get(own_flag.carrier)
                if intruder is not None and intruder.alive:
                    agent.target = intruder.pos
            return

        if agent.role == "escort" and enemy_flag.carrier is not None:
            carrier = game.by_id.get(enemy_flag.carrier)
            if carrier is not None:
                agent.target = carrier.pos
            return

        if agent.role in ("attack", "flank", "support", "reserve", "escort"):
            if game._distance(agent.pos, agent.target) <= 1:
                agent.target = enemy_flag.pos
                agent.stage = "assault"

    # -- планирование ------------------------------------------------------

    def plan(self, game) -> None:
        members = [a for a in game.agents if a.team == self.team and a.alive]
        if not members:
            return

        own_base = game.map.bases[self.team]
        enemy_flag = game.flags[1 - self.team]

        # носители флага получают задачу автоматически
        carriers = [a for a in members if a.carrying is not None]
        candidates = [a for a in members if a.carrying is None]
        for agent in carriers:
            agent.role = "return"
            agent.target = own_base

        # агенты, уже вышедшие на рубеж атаки, дальше идут прямо на флаг
        # и в перераспределении задач не участвуют -- иначе назначение
        # раз за разом возвращало их на ту же промежуточную клетку
        assault = [a for a in candidates if a.stage == "assault"]
        waiting = [a for a in candidates if a.stage != "assault"]
        for agent in assault:
            agent.role = "attack"
            agent.target = enemy_flag.pos
            self._adjust_target(game, agent, enemy_flag)
        candidates = waiting

        if candidates:
            tasks = self.build_tasks(game, len(candidates))
            matrix = task_mod.build_cost_matrix(
                game.cells, game.width, game.height,
                [a.pos for a in candidates], tasks,
            )
            total, assignment, method = task_mod.solve(matrix, self.assignment_mode)
            self.last_total = total
            self.last_method = method
            for agent, j in zip(candidates, assignment):
                if j < 0 or j >= len(tasks):
                    continue
                agent.role = tasks[j].kind
                agent.target = tasks[j].cell
                self.last_roles[agent.id] = tasks[j].kind
                self._adjust_target(game, agent, enemy_flag)

        ordered = sorted(members, key=priority_key)
        occupied = [a.pos for a in game.agents if a.alive]
        enemy_influence = game.influence[1 - self.team]

        # у кого маршрут к прежней цели ещё не до конца пройден -- тот его
        # сохраняет; пересчитываются только те, кому маршрут нужен заново
        kept = []
        fresh = []
        for agent in ordered:
            if (agent.target is not None
                    and self._planned.get(agent.id) == agent.target
                    and agent.remaining_steps() > 2):
                kept.append(agent)
            else:
                fresh.append(agent)
        kept_ids = {a.id for a in kept}

        paths = plan_team_paths(
            game.cells, game.width, game.height,
            fresh, self.movement_mode, enemy_influence, occupied, kept,
        )
        for agent in fresh:
            self._planned.pop(agent.id, None)
        for agent in fresh:
            if agent.id in paths:
                self._planned[agent.id] = agent.target

        for agent in members:
            if agent.id in kept_ids:
                continue
            path = paths.get(agent.id)
            if path:
                agent.set_path(path)
                game.stats["paths"] += 1
            else:
                # маршрут не найден -- агент ожидает следующего перепланирования
                agent.set_path([agent.pos])
                self.failures += 1

        # освобождение клеток, мешающих движению союзников
        self._resolve_crowding(game, members, paths, occupied)

        for agent in members:
            agent.update_state()

        game.stats["replans"] += 1

    def _resolve_crowding(self, game, members, paths, occupied) -> None:
        """Уступить дорогу: неподвижный агент сходит с чужого маршрута.

        Если стоящий агент занимает клетку, через которую проходит маршрут
        союзника, он смещается на ближайшую свободную клетку, не входящую
        ни в один маршрут. Без этого узкий проход у базы блокируется
        собственным охранником на весь матч.
        """
        occupied_set = set(occupied)
        busy = set()
        for path in paths.values():
            for idx in path[1:14]:
                busy.add(idx)

        for agent in members:
            if agent.pos not in busy:
                continue
            own_path = paths.get(agent.id)
            if own_path is not None and len(own_path) > 2:
                continue  # агент и так движется
            for cand in game._ring(agent.pos, 3):
                if cand == agent.pos or not game.map.is_free(cand):
                    continue
                if cand in occupied_set or cand in busy:
                    continue
                _, path, _ = astar(game.cells, game.width, game.height,
                                   agent.pos, cand, 1.0, None)
                if not path:
                    continue
                agent.set_path(path)
                agent.target = cand
                paths[agent.id] = path
                occupied_set.discard(agent.pos)
                occupied_set.add(cand)
                game.stats["yields"] = game.stats.get("yields", 0) + 1
                break


# ---------------------------------------------------------------------------
# вспомогательные функции выбора клеток
# ---------------------------------------------------------------------------

def _offset_cell(game, idx: int, dx: int, dy: int) -> int:
    """Сместить клетку, оставаясь в пределах поля."""
    x, y = idx % game.width, idx // game.width
    nx = min(max(0, x + dx), game.width - 1)
    ny = min(max(0, y + dy), game.height - 1)
    return ny * game.width + nx


def _pick_free(game, idx: int, radius: int = 6) -> int:
    """Ближайшая свободная клетка к заданной (поиск по кольцам)."""
    if game.map.is_free(idx):
        return idx
    x0, y0 = idx % game.width, idx // game.width
    for r in range(1, radius + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                x, y = x0 + dx, y0 + dy
                if not game.map.is_inside(x, y):
                    continue
                cand = y * game.width + x
                if game.map.is_free(cand):
                    return cand
    return idx
