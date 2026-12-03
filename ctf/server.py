"""TCP-сервер обмена с клиентом Unity.

Схема потоков:
    * основной поток  -- шаг симуляции, постановка сообщений в очередь отправки;
    * поток чтения    -- принимает данные, разбирает кадры, кладёт в очередь;
    * поток записи    -- берёт сообщения из очереди и отправляет в сокет.

Очереди (``queue.Queue``) исключают блокировку симуляции на вводе-выводе:
если клиент не успевает, отправка просто отстаёт, а расчёт продолжается.
"""

from __future__ import annotations

import queue
import socket
import threading
import time
from typing import List, Optional

from . import config
from .protocol import MessageReader, encode


class BridgeServer:
    def __init__(self, host: str = config.SERVER_HOST,
                 port: int = config.SERVER_PORT) -> None:
        self.host = host
        self.port = port

        self._server: Optional[socket.socket] = None
        self._client: Optional[socket.socket] = None

        self._outbox: "queue.Queue[Optional[dict]]" = queue.Queue()
        self._inbox: "queue.Queue[Optional[dict]]" = queue.Queue()

        self._reader = MessageReader()
        self._threads: List[threading.Thread] = []
        self._running = False
        self.connected_at: Optional[float] = None

    # -- жизненный цикл ----------------------------------------------------

    def start(self, timeout: float = 60.0) -> None:
        """Открыть порт и дождаться подключения клиента."""
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((self.host, self.port))
        self._server.listen(1)
        self._server.settimeout(timeout)

        print(f"[bridge] ожидание подключения на {self.host}:{self.port} ...",
              flush=True)
        try:
            self._client, addr = self._server.accept()
        except socket.timeout:
            raise RuntimeError(
                "клиент не подключился за отведённое время")
        self._client.settimeout(None)
        self.connected_at = time.time()
        print(f"[bridge] клиент подключён: {addr[0]}:{addr[1]}", flush=True)

        self._running = True
        self._threads = [
            threading.Thread(target=self._read_loop, daemon=True),
            threading.Thread(target=self._write_loop, daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def close(self) -> None:
        self._running = False
        self._outbox.put(None)
        try:
            if self._client is not None:
                self._client.shutdown(socket.SHUT_RDWR)
                self._client.close()
        except OSError:
            pass
        try:
            if self._server is not None:
                self._server.close()
        except OSError:
            pass
        for thread in self._threads:
            thread.join(timeout=1.0)
        self._threads = []

    # -- обмен -------------------------------------------------------------

    def send(self, message: dict) -> None:
        if self._client is None:
            return
        self._outbox.put(message)

    def recv(self, timeout: Optional[float] = None) -> Optional[dict]:
        try:
            return self._inbox.get(timeout=timeout)
        except queue.Empty:
            return None

    def pending(self) -> int:
        return self._outbox.qsize()

    # -- потоки ------------------------------------------------------------

    def _read_loop(self) -> None:
        assert self._client is not None
        while self._running:
            try:
                data = self._client.recv(65536)
            except OSError:
                break
            if not data:
                break
            for message in self._reader.feed(data):
                self._inbox.put(message)
        self._inbox.put(None)

    def _write_loop(self) -> None:
        assert self._client is not None
        while self._running:
            message = self._outbox.get()
            if message is None:
                break
            try:
                self._client.sendall(encode(message))
            except OSError:
                break
