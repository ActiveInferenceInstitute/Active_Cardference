"""Serve the Cardference table on loopback with the Python standard library."""

from __future__ import annotations

import argparse
import json
import re
import sys
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from typing import Any, Final, cast

from gnn_cards.dashboard.evidence import build_evidence
from gnn_cards.dashboard.model_inspection import (
    UnknownModelError,
    UnknownTensorError,
    inspect_model,
    inspect_tensor,
    list_models,
)
from gnn_cards.dashboard.session import TableError, TableStore

_STATIC: Final = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/table.css": ("table.css", "text/css; charset=utf-8"),
    "/table.js": ("table.js", "text/javascript; charset=utf-8"),
    "/lab.css": ("lab.css", "text/css; charset=utf-8"),
    "/lab.js": ("lab.js", "text/javascript; charset=utf-8"),
}
_CSP: Final = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)
_BODY_LIMIT: Final = 4096
_RESOURCE_ID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}"
_MODEL_ROUTE = re.compile(rf"/api/models/({_RESOURCE_ID})(?:/tensors/({_RESOURCE_ID}))?")


class TableServer(HTTPServer):
    """Serialize bounded table operations and retain no player data on disk."""

    def __init__(self, port: int, store: TableStore | None = None) -> None:
        self.store = store if store is not None else TableStore()
        super().__init__(("127.0.0.1", port), TableHandler)


class TableHandler(BaseHTTPRequestHandler):
    """Exact static paths and same-origin JSON actions."""

    server_version = "CardferenceTable"
    sys_version = ""

    def setup(self) -> None:
        self.request.settimeout(5.0)
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:
        # Session identifiers and request data stay out of the server logs.
        pass

    @property
    def table_server(self) -> TableServer:
        return cast(TableServer, self.server)

    def _trusted_host(self) -> str:
        host = self.headers.get("Host", "")
        port = self.table_server.server_port
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            raise TableError("Open the local table URL printed by the server.", status=403)
        return host

    def _write(self, status: int, content_type: str, content: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        with suppress(ConnectionError, TimeoutError):
            self.end_headers()
            self.wfile.write(content)

    def _json(self, status: int, content: dict[str, Any]) -> None:
        encoded = json.dumps(content, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self._write(status, "application/json; charset=utf-8", encoded)

    def _error(self, exc: TableError) -> None:
        body: dict[str, Any] = {"error": str(exc)}
        if exc.table is not None:
            body["table"] = exc.table
        self._json(exc.status, body)

    def do_GET(self) -> None:
        try:
            self._trusted_host()
            if self.path == "/api/catalog":
                self._json(200, self.table_server.store.metadata())
            elif self.path == "/api/models":
                self._json(200, {"models": list_models()})
            elif self.path == "/api/evidence":
                self._json(200, build_evidence())
            elif match := _MODEL_ROUTE.fullmatch(self.path):
                model_id, tensor_id = match.groups()
                self._serve_model(model_id, tensor_id)
            elif self.path in _STATIC:
                name, content_type = _STATIC[self.path]
                asset = files("gnn_cards.dashboard").joinpath("web", name)
                self._write(200, content_type, asset.read_bytes())
            else:
                raise TableError("Page not found.", status=404)
        except TableError as exc:
            self._error(exc)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Dashboard read error: {type(exc).__name__}", file=sys.stderr)
            self._error(
                TableError("This dashboard resource is currently unavailable.", status=500)
            )

    def _serve_model(self, model_id: str, tensor_id: str | None) -> None:
        try:
            data = (
                inspect_model(model_id)
                if tensor_id is None
                else inspect_tensor(model_id, tensor_id)
            )
        except (UnknownModelError, UnknownTensorError) as exc:
            raise TableError("Model or tensor not found.", status=404) from exc
        self._json(200, data)

    def _body(self) -> dict[str, Any]:
        sizes = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get_content_type() != "application/json"
            or self.headers.get("Transfer-Encoding") is not None
            or len(sizes) != 1
            or not sizes[0].isascii()
            or not sizes[0].isdecimal()
        ):
            raise TableError("Send one JSON request body.")
        if len(sizes[0]) > 4 or int(sizes[0]) > _BODY_LIMIT:
            raise TableError("The request is too large.", status=413)
        size = int(sizes[0])
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("incomplete body")
            payload = json.loads(raw)
        except (UnicodeError, ValueError, RecursionError, TimeoutError) as exc:
            raise TableError("The request is not valid JSON.") from exc
        if not isinstance(payload, dict):
            raise TableError("Send a JSON object.")
        return payload

    def _start(self, body: dict[str, Any]) -> dict[str, Any]:
        game, strategy, replaces = body.get("game"), body.get("strategy"), body.get("replaces")
        players, seat, roster = body.get("players"), body.get("seat"), body.get("roster")
        advisor = body.get("advisor", "gnn")
        if (
            body.keys() - {"game", "strategy", "replaces", "players", "seat", "roster", "advisor"}
            or not isinstance(game, str)
            or not isinstance(strategy, str)
            or not isinstance(advisor, str)
            or (replaces is not None and not isinstance(replaces, str))
            or (players is not None and type(players) is not int)
            or (seat is not None and type(seat) is not int)
            or (roster is not None and (
                not isinstance(roster, list)
                or any(peer is not None and not isinstance(peer, str) for peer in roster)
            ))
        ):
            raise TableError("Choose a game, seat count, and peer strategies.")
        return self.table_server.store.start(
            game, strategy, replaces, players=players, seat=seat, roster=roster, advisor=advisor,
        )

    def _act(self, body: dict[str, Any]) -> dict[str, Any]:
        table, revision, action = body.get("id"), body.get("revision"), body.get("action")
        steps = body.get("steps", 1)
        required = {"id", "revision", "action"}
        if (
            not required <= body.keys() <= required | {"steps"}
            or not isinstance(table, str)
            or type(revision) is not int
            or revision < 0
            or type(action) not in (str, int)
            or type(steps) is not int
        ):
            raise TableError("Send the table, current decision, and selected move.")
        return self.table_server.store.act(table, revision, cast(str | int, action), steps=steps)

    def do_POST(self) -> None:
        try:
            host = self._trusted_host()
            if self.headers.get("Origin") != f"http://{host}":
                raise TableError("Submit moves from the local table page.", status=403)
            if self.path == "/api/start":
                self._json(201, self._start(self._body()))
            elif self.path == "/api/act":
                self._json(200, self._act(self._body()))
            else:
                raise TableError("Page not found.", status=404)
        except TableError as exc:
            self._error(exc)
        except (RuntimeError, ValueError) as exc:
            print(f"Local table error: {type(exc).__name__}", file=sys.stderr)
            self._error(TableError("The local engine could not complete this request.", status=500))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="loopback port (default: 8765)")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    with TableServer(args.port) as server:
        print(f"Cardference table: http://127.0.0.1:{server.server_port}", flush=True)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
