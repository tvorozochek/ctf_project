"""Правила матча и главный цикл симуляции.

Порядок обработки одного тика (раздел 2.2 главы 2):
    1) уменьшение таймеров возрождения, возврат агентов на поле;
    2) перепланирование отрядов (каждые REPLAN_TICKS тиков);
    3) шаги агентов по маршрутам;
    4) разрешение меток (выбывание агентов);
    5) обновление состояния флагов;
    6) проверка условий окончания матча.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import config
from .agent import Agent
from .grid_map import GameMap
from .influence import compute_influence
from .squad import Squad


@dataclass
class Flag:
    team: int          # команда-владелец флага
    home: int          # клетка базы
    pos: int           # текущая клетка (база либо позиция носителя)
    carrier: Optional[int] = None   # id агента-носителя


class Game:
    def __init__(
        self,
        seed: int = 1,
        team_size: int = config.TEAM_SIZE,
        movement_mode: str = config.MOVEMENT_MODE,
        assignment_mode: str = config.ASSIGNMENT_MODE,
        max_ticks: int = config.TIME_LIMIT_TICKS,
        captures: int = config.CAPTURES_TO_WIN,
        width: int = config.WIDTH,
        height: int = config.HEIGHT,
    ) -> None:
        self.width = width
        self.height = height
        self.map = GameMap.generate(width, height, seed)
        self.cells = self.map.cells
        self.seed = seed
        self.team_size = team_size
        self.max_ticks = max_ticks
        self.captures_to_win = captures

        self.movement_mode = movement_mode
        self.assignment_mode = assignment_mode

        self.tick = 0
        self.score = [0, 0]
        self.finished = False
        self.winner: Optional[int] = None
        self.events: List[dict] = []

        # отдельный генератор для разрешения одновременных меток:
        # делает исход столкновения недетерминированным, но воспроизводимым
        self.rng = random.Random(seed * 7919 + 13)

        self.flags: Dict[int, Flag] = {
            0: Flag(team=0, home=self.map.bases[0], pos=self.map.bases[0]),
            1: Flag(team=1, home=self.map.bases[1], pos=self.map.bases[1]),
        }
        # сколько ещё тиков брошенный флаг пролежит на земле до автовозврата
        self.flag_timer: Dict[int, int] = {0: 0, 1: 0}

        self.agents: List[Agent] = []
        self.by_id: Dict[int, Agent] = {}
        self.squads = {
            0: Squad(0, movement_mode, assignment_mode),
            1: Squad(1, movement_mode, assignment_mode),
        }

        self.influence = {
            0: [0.0] * (width * height),
            1: [0.0] * (width * height),
        }
        self.stats = {"replans": 0, "paths": 0, "waits": 0, "ticks": 0}

        self._create_agents()
        self._update_influence()

    # -- инициализация -----------------------------------------------------

    def _create_agents(self) -> None:
        for team in (0, 1):
            spawns = list(self.map.spawns[team])
            for i in range(self.team_size):
                pos = spawns[i] if i < len(spawns) else self._any_free()
                agent = Agent(team * self.team_size + i, team, pos, pos)
                self.agents.append(agent)
                self.by_id[agent.id] = agent

    def _any_free(self) -> int:
        used = {a.pos for a in self.agents}
        for idx in range(len(self.cells)):
            if self.cells[idx] == config.CELL_FREE and idx not in used:
                return idx
        return self.map.bases[0]

    # -- главный цикл ------------------------------------------------------

    def step(self) -> None:
        if self.finished:
            return
        self.tick += 1
        self.events = []

        self._update_respawns()

        if self.tick % config.REPLAN_TICKS == 1:
            self._update_influence()
            self.squads[0].plan(self)
            self.squads[1].plan(self)

        self._move_all()
        self._resolve_tags()
        self._sync_flags()
        self._tick_dropped_flags()
        self._check_end()
        self.stats["ticks"] = self.tick

    def run(self, max_ticks: Optional[int] = None) -> int:
        limit = max_ticks if max_ticks is not None else self.max_ticks
        while not self.finished and self.tick < limit:
            self.step()
        return self.tick

    def play(self) -> dict:
        """Провести матч до конца и вернуть итоговую сводку."""
        self.run()
        return self.result()

    # -- шаги --------------------------------------------------------------

    def _update_respawns(self) -> None:
        for agent in self.agents:
            if agent.alive:
                if agent.invuln > 0:
                    agent.invuln -= 1
                continue
            agent.respawn_timer -= 1
            if agent.respawn_timer <= 0:
                agent.respawn(self._free_spawn(agent))
                self._event("respawn", agent=agent.id, cell=agent.pos)

    def _free_spawn(self, agent: Agent) -> int:
        occupied = {a.pos for a in self.agents if a.alive}
        base = self.map.bases[agent.team]
        for idx in self.map.spawns[agent.team]:
            if idx not in occupied:
                return idx
        for idx in self._ring(base, 4):
            if self.map.is_free(idx) and idx not in occupied:
                return idx
        return base

    def _ring(self, center: int, radius: int) -> List[int]:
        x0, y0 = center % self.width, center // self.width
        out: List[int] = []
        for r in range(1, radius + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    x, y = x0 + dx, y0 + dy
                    if self.map.is_inside(x, y):
                        out.append(y * self.width + x)
        return out

    def _move_all(self) -> None:
        occupied = {a.pos: a.id for a in self.agents if a.alive}

        for agent in self.agents:
            if not agent.alive:
                continue
            if agent.tag_timer > 0:
                agent.tag_timer -= 1
            if agent.move_timer > 0:
                agent.move_timer -= 1
                continue
            if agent.path_pos + 1 >= len(agent.path):
                continue

            nxt = agent.path[agent.path_pos + 1]
            if nxt in occupied and occupied[nxt] != agent.id:
                # клетка занята -- ждём следующего тика
                agent.move_timer = 0
                self.stats["waits"] += 1
                continue

            occupied.pop(agent.pos, None)
            agent.pos = nxt
            agent.path_pos += 1
            agent.move_timer = config.STEP_TICKS
            agent.steps += 1
            occupied[nxt] = agent.id

            self._on_enter_cell(agent)

    def _on_enter_cell(self, agent: Agent) -> None:
        enemy_team = 1 - agent.team
        enemy_flag = self.flags[enemy_team]

        # подбор флага противника: контакт с флагом (радиус 1 клетка)
        if (agent.carrying is None
                and enemy_flag.carrier is None
                and self._distance(agent.pos, enemy_flag.pos)
                <= config.FLAG_CONTACT_RADIUS):
            enemy_flag.carrier = agent.id
            agent.on_flag_pickup(enemy_team)
            self._event("pickup", team=agent.team, agent=agent.id,
                        cell=agent.pos)

        # захват: носитель дошёл до своей базы
        if agent.carrying is not None and agent.pos == self.map.bases[agent.team]:
            self.score[agent.team] += 1
            flag = self.flags[agent.carrying]
            flag.carrier = None
            flag.pos = flag.home
            agent.carrying = None
            agent.captures += 1
            self._event("capture", team=agent.team, agent=agent.id,
                        score=self.score[agent.team], cell=agent.pos)
            self._update_influence()

    def _resolve_tags(self) -> None:
        """Одновременное разрешение меток.

        Сначала собираются все намерения по состоянию на начало фазы,
        затем они применяются. Так порядок идентификаторов агентов не даёт
        первой команде преимущества «первого удара».
        """
        intents = []
        for agent in self.agents:
            if not agent.alive or agent.tag_timer > 0:
                continue
            victim = self._enemy_near(agent)
            if victim is None:
                continue
            intents.append((agent, victim))

        # Порядок разрешения меток внутри тика случаен, но воспроизводим.
        # Агент, выбывший раньше в этом же тике, уже не успевает поставить метку.
        # Без этого правила лобое лобовое столкновение ведёт к взаимному выбыванию.
        self.rng.shuffle(intents)

        for agent, victim in intents:
            if not agent.alive:
                continue
            agent.tag_timer = config.TAG_COOLDOWN_TICKS
            agent.tags += 1
            if victim.alive:
                self._eliminate(victim, agent.id)

    def _distance(self, a: int, b: int) -> int:
        """Расстояние Чебышёва между клетками."""
        return max(abs(a % self.width - b % self.width),
                   abs(a // self.width - b // self.width))

    def _enemy_near(self, agent: Agent) -> Optional[Agent]:
        ax, ay = agent.pos % self.width, agent.pos // self.width
        best: Optional[Agent] = None
        best_dist = 99
        for other in self.agents:
            if other.team == agent.team or not other.alive or other.invuln > 0:
                continue
            ox, oy = other.pos % self.width, other.pos // self.width
            dist = max(abs(ax - ox), abs(ay - oy))
            if dist <= 1 and dist < best_dist:
                best_dist = dist
                best = other
        return best

    def _eliminate(self, victim: Agent, by: Optional[int] = None) -> None:
        if victim.carrying is not None:
            flag = self.flags[victim.carrying]
            flag.carrier = None
            if config.FLAG_DROP_ON_DEATH:
                # флаг остаётся там, где погиб носитель: союзники подхватывают эстафету
                flag.pos = victim.pos
                self.flag_timer[flag.team] = config.FLAG_DROP_RETURN_TICKS
                self._event("flag_drop", team=flag.team, cell=flag.pos)
            else:
                flag.pos = flag.home
                self.flag_timer[flag.team] = 0
                self._event("flag_return", team=flag.team)
        victim.on_eliminated()
        victim.respawn_timer += self.rng.randint(0, config.RESPAWN_JITTER)
        self._event("tag", agent=victim.id, by=by, cell=victim.pos)

    def _tick_dropped_flags(self) -> None:
        """Брошенный флаг лежит ограниченное время, затем возвращается на базу."""
        if not config.FLAG_DROP_ON_DEATH:
            return
        for team, flag in self.flags.items():
            if flag.carrier is not None or flag.pos == flag.home:
                self.flag_timer[team] = 0
                continue
            self.flag_timer[team] -= 1
            if self.flag_timer[team] <= 0:
                flag.pos = flag.home
                self.flag_timer[team] = 0
                self._event("flag_return", team=team)

    def _sync_flags(self) -> None:
        for flag in self.flags.values():
            if flag.carrier is not None:
                carrier = self.by_id.get(flag.carrier)
                if carrier is not None and carrier.alive:
                    flag.pos = carrier.pos
                else:
                    flag.carrier = None
                    flag.pos = flag.home

    def _check_end(self) -> None:
        for team in (0, 1):
            if self.score[team] >= self.captures_to_win:
                self.finished = True
                self.winner = team
                self._event("match_end", winner=team)
                return
        if self.tick >= self.max_ticks:
            self.finished = True
            if self.score[0] != self.score[1]:
                self.winner = 0 if self.score[0] > self.score[1] else 1
            else:
                self.winner = None
            self._event("match_end", winner=self.winner)

    def _update_influence(self) -> None:
        for team in (0, 1):
            enemy = 1 - team
            sources = [a.pos for a in self.agents if a.team == enemy and a.alive]
            self.influence[team] = compute_influence(
                self.cells, self.width, self.height, sources)

    # -- сервис ------------------------------------------------------------

    def _event(self, kind: str, **payload) -> None:
        event = {"type": kind, "tick": self.tick}
        event.update(payload)
        self.events.append(event)

    def state(self) -> dict:
        return {
            "tick": self.tick,
            "time": round(self.tick * config.DT, 2),
            "agents": [a.to_dict() for a in self.agents],
            "flags": {
                str(team): {"pos": flag.pos, "carrier": flag.carrier,
                            "home": flag.home}
                for team, flag in self.flags.items()
            },
            "score": list(self.score),
            "events": self.events,
            "finished": self.finished,
            "winner": self.winner,
        }

    def result(self) -> dict:
        return {
            "seed": self.seed,
            "movement_mode": self.movement_mode,
            "assignment_mode": self.assignment_mode,
            "ticks": self.tick,
            "score": list(self.score),
            "winner": self.winner,
            "stats": dict(self.stats),
            "agents": [
                {
                    "id": a.id, "team": a.team,
                    "steps": a.steps, "tags": a.tags,
                    "deaths": a.deaths, "captures": a.captures,
                }
                for a in self.agents
            ],
        }
