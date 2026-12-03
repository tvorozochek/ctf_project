"""Модель агента: данные и конечный автомат состояний.

Состояния:
    IDLE          -- цель достигнута, ожидание перепланирования;
    MOVE_TO_TARGET-- движение к назначенной задаче;
    CAPTURE_FLAG  -- подбор флага противника (переходное);
    RETURN_FLAG   -- носитель флага движется на свою базу;
    CHASE         -- перехват носителя своего флага;
    DEFEND        -- охрана базы;
    RESPAWN       -- выбыл, ожидает возрождения.

Автомат не принимает решений о цели -- цель выдаёт отряд (``squad.py``),
агент лишь отражает её в состоянии и хранит маршрут.
"""

from __future__ import annotations

from typing import List, Optional

from . import config


class Agent:
    __slots__ = (
        "id", "team", "pos", "spawn", "state", "alive",
        "respawn_timer", "move_timer", "tag_timer",
        "carrying", "role", "target", "path", "path_pos",
        "steps", "tags", "deaths", "captures", "invuln", "stage",
    )

    def __init__(self, agent_id: int, team: int, pos: int, spawn: int) -> None:
        self.id = agent_id
        self.team = team
        self.pos = pos
        self.spawn = spawn

        self.state = "IDLE"
        self.alive = True
        self.respawn_timer = 0
        self.move_timer = 0
        self.tag_timer = 0
        self.invuln = 0

        self.carrying: Optional[int] = None   # команда, чей флаг несём
        self.role = "support"
        self.target: Optional[int] = None
        # стадия: "move" -- идёт на рубеж, "assault" -- уже идёт на флаг,
        # "hold" -- держит позицию (охрана). Нужна, чтобы агент, вышедший
        # на рубеж, не получал на следующем перепланировании ту же задачу
        # и не топтался на средней линии весь матч.
        self.stage = "move"

        self.path: List[int] = [pos]
        self.path_pos = 0

        # статистика для главы 3
        self.steps = 0
        self.tags = 0
        self.deaths = 0
        self.captures = 0

    # -- маршрут -----------------------------------------------------------

    def set_path(self, path: List[int]) -> None:
        if not path or path[0] != self.pos:
            self.path = [self.pos] + list(path)
        else:
            self.path = list(path)
        self.path_pos = 0

    def next_cell(self) -> Optional[int]:
        if self.path_pos + 1 >= len(self.path):
            return None
        return self.path[self.path_pos + 1]

    def path_finished(self) -> bool:
        return self.path_pos + 1 >= len(self.path)

    def remaining_steps(self) -> int:
        return max(0, len(self.path) - 1 - self.path_pos)

    # -- автомат состояний -------------------------------------------------

    def update_state(self) -> None:
        if not self.alive:
            self.state = "RESPAWN"
            return
        if self.carrying is not None:
            self.state = "RETURN_FLAG"
            return
        if self.role == "intercept":
            self.state = "CHASE"
            return
        if self.role == "defend":
            self.state = "DEFEND"
            return
        if self.path_finished():
            self.state = "IDLE"
        else:
            self.state = "MOVE_TO_TARGET"

    def on_flag_pickup(self, flag_team: int) -> None:
        self.carrying = flag_team
        self.state = "CAPTURE_FLAG"

    def on_eliminated(self) -> None:
        self.alive = False
        self.respawn_timer = config.RESPAWN_TICKS
        self.carrying = None
        self.path = [self.pos]
        self.path_pos = 0
        self.state = "RESPAWN"
        self.invuln = 0
        self.deaths += 1

    def respawn(self, pos: int) -> None:
        self.alive = True
        self.pos = pos
        self.respawn_timer = 0
        self.move_timer = 0
        self.tag_timer = 0
        self.invuln = config.RESPAWN_INVULN_TICKS
        self.carrying = None
        self.path = [pos]
        self.path_pos = 0
        self.target = None
        self.stage = "move"
        self.state = "IDLE"

    # -- представление для визуализации -----------------------------------

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "team": self.team,
            "pos": self.pos,
            "state": self.state,
            "alive": self.alive,
            "carrying": self.carrying,
            "role": self.role,
            "target": self.target,
            "invuln": self.invuln > 0,
            "path": self.path[self.path_pos:],
        }
