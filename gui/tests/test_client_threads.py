from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from enaible2_gui.client.api import POOL_MAX_CONNECTIONS, ClientClosedError, StationClient

THREADS = 300


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.connections = 0  # opened in total
        self.active = 0  # currently open
        self.max_active = 0
        self.lock = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, like uvicorn

    def setup(self) -> None:
        super().setup()
        server = self.server
        assert isinstance(server, _Server)
        with server.lock:
            server.connections += 1
            server.active += 1
            server.max_active = max(server.max_active, server.active)

    def finish(self) -> None:
        try:
            super().finish()
        finally:
            server = self.server
            assert isinstance(server, _Server)
            with server.lock:
                server.active -= 1

    def do_GET(self) -> None:
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server():
    srv = _Server()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


def _open_fds() -> int:
    return len(list(Path("/proc/self/fd").iterdir()))


def _run_short_lived_threads(client: StationClient, n: int, *, parallel: int = 1) -> None:
    errors: list[BaseException] = []

    def work() -> None:
        try:
            client.health_live()
        except BaseException as exc:  # pragma: no cover - reporting only
            errors.append(exc)

    for start in range(0, n, parallel):
        batch = [
            threading.Thread(target=work, name=f"inspection-{i}")
            for i in range(start, min(n, start + parallel))
        ]
        for t in batch:
            t.start()
        for t in batch:
            t.join(10)
    assert not errors, errors[:3]


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="counts open descriptors via /proc")
def test_many_short_lived_threads_share_one_bounded_pool(server):
    client = StationClient(f"http://127.0.0.1:{server.server_port}")
    try:
        _run_short_lived_threads(client, 5)  # warm up the pool for a fair comparison
        before, opened = _open_fds(), server.connections
        _run_short_lived_threads(client, THREADS)  # sequential, one inspection after another
        # Sequential requests reuse a single connection.
        assert server.connections - opened <= 1
        _run_short_lived_threads(client, THREADS, parallel=12)  # and several at once
        after = _open_fds()

        assert server.max_active <= POOL_MAX_CONNECTIONS
        assert after - before <= POOL_MAX_CONNECTIONS
    finally:
        client.close()
    assert client._http is None


def test_timeout_per_request_still_applies():
    seen: list[float | None] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={})

    client = StationClient("http://x", read_timeout_s=10.0, transport=httpx.MockTransport(handle))
    client.request("GET", "/a")
    client.request("GET", "/b", read_timeout_s=40.0)
    t = threading.Thread(target=lambda: client.request("GET", "/c", read_timeout_s=180.0))
    t.start()
    t.join(5)
    assert seen == [10.0, 40.0, 180.0]
    client.close()
    with pytest.raises(ClientClosedError):
        client.request("GET", "/d")
