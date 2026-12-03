"""Точка входа системы.

Режимы запуска:
    headless -- расчёт без визуализации (используется в экспериментах);
    render   -- расчёт с отправкой состояния в Unity в реальном времени;
    step     -- пошаговый режим: тик выполняется по команде из Unity.

Примеры:
    python main.py --mode headless --seed 11
    python main.py --mode headless --matches 20 --json results.json
    python main.py --mode render --seed 11
    python main.py --mode step --seed 11 --port 5555
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

from ctf import config
from ctf.game import Game
from ctf.protocol import init_message, state_message
from ctf.server import BridgeServer


# ---------------------------------------------------------------------------
# режим без визуализации
# ---------------------------------------------------------------------------

def run_headless(args) -> int:
    results: List[dict] = []
    started = time.perf_counter()

    for offset in range(args.matches):
        seed = args.seed + offset
        game = Game(
            seed=seed,
            team_size=args.team_size,
            movement_mode=args.movement,
            assignment_mode=args.assign,
            max_ticks=args.max_ticks,
        )
        result = game.play()
        result["seconds"] = round(time.perf_counter() - started, 3)
        results.append(result)

        print(f"матч {offset + 1}/{args.matches}  seed={seed}  "
              f"режим={args.movement}/{args.assign}  "
              f"тиков={result['ticks']}  счёт={result['score'][0]}:"
              f"{result['score'][1]}", flush=True)

        if args.ascii:
            print(game.map.to_ascii(game.agents, game.flags.values()))
            print()

    elapsed = time.perf_counter() - started
    wins = [0, 0, 0]
    for result in results:
        if result["winner"] is None:
            wins[2] += 1
        else:
            wins[result["winner"]] += 1

    print()
    print(f"матчей: {len(results)}   время: {elapsed:.2f} с   "
          f"({len(results) / elapsed:.2f} матч/с)")
    print(f"победы команд: 0 -- {wins[0]}, 1 -- {wins[1]}, ничьих -- {wins[2]}")

    total_stats = {"replans": 0, "paths": 0, "waits": 0}
    for result in results:
        for key in total_stats:
            total_stats[key] += result["stats"].get(key, 0)
    print("суммарно: перепланирований={replans}, маршрутов={paths}, "
          "ожиданий={waits}".format(**total_stats))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(f"результаты сохранены: {args.json}")
    return 0


# ---------------------------------------------------------------------------
# режимы с визуализацией
# ---------------------------------------------------------------------------

def _make_game(args) -> Game:
    return Game(
        seed=args.seed,
        team_size=args.team_size,
        movement_mode=args.movement,
        assignment_mode=args.assign,
        max_ticks=args.max_ticks,
    )


def run_render(args) -> int:
    game = _make_game(args)
    bridge = BridgeServer(args.host, args.port)

    try:
        bridge.start(timeout=args.wait)
    except RuntimeError as error:
        print(f"[bridge] {error}", file=sys.stderr)
        return 2

    bridge.send(init_message(game))
    period = config.DT / max(0.1, args.speed)

    try:
        while not game.finished:
            game.step()
            bridge.send(state_message(game))

            for message in _drain(bridge):
                if message.get("type") == "cmd" and message.get("action") == "quit":
                    print("[bridge] получена команда quit")
                    return 0

            time.sleep(period)
    except KeyboardInterrupt:
        print("\n[bridge] прервано пользователем")
    finally:
        bridge.send({"type": "end", "result": game.result()})
        time.sleep(0.2)
        bridge.close()

    print(f"матч завершён: {game.tick} тиков, счёт {game.score[0]}:{game.score[1]}")
    return 0


def run_step(args) -> int:
    game = _make_game(args)
    bridge = BridgeServer(args.host, args.port)

    try:
        bridge.start(timeout=args.wait)
    except RuntimeError as error:
        print(f"[bridge] {error}", file=sys.stderr)
        return 2

    bridge.send(init_message(game))
    bridge.send(state_message(game))

    try:
        while not game.finished:
            message = bridge.recv(timeout=args.wait)
            if message is None:
                print("[bridge] клиент отключился", file=sys.stderr)
                break
            if message.get("type") == "cmd":
                action = message.get("action")
                if action == "quit":
                    break
                if action == "step":
                    game.step()
                    bridge.send(state_message(game))
            elif message.get("type") == "ready":
                print("[bridge] клиент готов")
    except KeyboardInterrupt:
        print("\n[bridge] прервано пользователем")
    finally:
        bridge.send({"type": "end", "result": game.result()})
        time.sleep(0.2)
        bridge.close()

    print(f"пошаговый режим завершён: {game.tick} тиков")
    return 0


def _drain(bridge: BridgeServer) -> List[dict]:
    messages: List[dict] = []
    while True:
        message = bridge.recv(timeout=0.0)
        if message is None:
            break
        messages.append(message)
    return messages


# ---------------------------------------------------------------------------
# разбор аргументов
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Моделирование матча с захватом флага: группа ботов "
                    "на сетке 40x24")
    parser.add_argument("--mode", choices=["headless", "render", "step"],
                        default="headless", help="режим запуска")
    parser.add_argument("--seed", type=int, default=11,
                        help="начальное зерно генератора карты")
    parser.add_argument("--matches", type=int, default=1,
                        help="число матчей (только для headless)")
    parser.add_argument("--movement",
                        choices=["independent", "penalty", "coop"],
                        default=config.MOVEMENT_MODE,
                        help="режим движения группы")
    parser.add_argument("--assign", choices=["greedy", "exact"],
                        default=config.ASSIGNMENT_MODE,
                        help="способ распределения задач")
    parser.add_argument("--team-size", type=int, default=config.TEAM_SIZE,
                        help="агентов в одной команде (по умолчанию "
                             f"{config.TEAM_SIZE})")
    parser.add_argument("--max-ticks", type=int,
                        default=config.TIME_LIMIT_TICKS,
                        help="лимит тиков на матч")
    parser.add_argument("--host", default=config.SERVER_HOST)
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="ускорение визуализации (1.0 = реальное время)")
    parser.add_argument("--wait", type=float, default=60.0,
                        help="ожидание подключения клиента, с")
    parser.add_argument("--json", default=None,
                        help="файл для сохранения результатов")
    parser.add_argument("--ascii", action="store_true",
                        help="печатать карту после матча")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "headless":
        return run_headless(args)
    if args.mode == "render":
        return run_render(args)
    return run_step(args)


if __name__ == "__main__":
    sys.exit(main())
