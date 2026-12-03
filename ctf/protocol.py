"""Протокол обмена данными между симуляцией и Unity.

Кадр: 4 байта длины (big-endian, uint32) + полезная нагрузка JSON UTF-8.
Заголовок длины позволяет читать поток независимо от границ пакетов TCP.

Типы сообщений (таблица 5 главы 2):
    init   -- размеры поля, карта, константы; отправляется один раз;
    state  -- состояние на текущем тике;
    ready  -- подтверждение готовности клиента;
    cmd    -- команда клиента (step / pause / set_speed / quit);
    end    -- матч завершён, итоговая сводка.
"""

from __future__ import annotations

import json
import struct
from typing import List

HEADER = struct.Struct(">I")
HEADER_SIZE = HEADER.size


def encode(message: dict) -> bytes:
    """Упаковать словарь в кадр."""
    payload = json.dumps(message, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return HEADER.pack(len(payload)) + payload


class MessageReader:
    """Накопительный разборщик потока на кадры."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> List[dict]:
        self._buffer.extend(data)
        out: List[dict] = []
        while len(self._buffer) >= HEADER_SIZE:
            size = HEADER.unpack_from(self._buffer, 0)[0]
            if len(self._buffer) < HEADER_SIZE + size:
                break
            body = bytes(self._buffer[HEADER_SIZE:HEADER_SIZE + size])
            del self._buffer[:HEADER_SIZE + size]
            try:
                out.append(json.loads(body.decode("utf-8")))
            except (ValueError, UnicodeDecodeError):
                continue
        return out


def init_message(game) -> dict:
    return {
        "type": "init",
        "map": game.map.to_dict(),
        "dt": 0.1,
        "step_ticks": 4,
        "team_size": game.team_size,
        "captures_to_win": game.captures_to_win,
        "time_limit_ticks": game.max_ticks,
        "movement_mode": game.movement_mode,
        "assignment_mode": game.assignment_mode,
    }


def state_message(game) -> dict:
    message = {"type": "state"}
    message.update(game.state())
    return message
