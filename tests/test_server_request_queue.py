# Copyright © 2026 Apple Inc.

"""Tests for the listen backlog of the MLX HTTP server.

The server module imports mlx.core, so it needs the Metal backend. The
server class is compiled from its own source, so the backlog is checked on
every host, without the backend and without opening a socket.
"""

import ast
import importlib
import inspect
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "mlx_lm" / "server.py"

MIN_REQUEST_QUEUE_SIZE = 128

try:
    from mlx_lm import server as mlx_lm_server

    IMPORT_ERROR = None
except Exception as exc:  # The Metal backend can be missing on a headless host.
    mlx_lm_server = None
    IMPORT_ERROR = exc

METAL_REASON = "requires the Metal backend"
if IMPORT_ERROR is not None:
    METAL_REASON = f"{METAL_REASON}: {IMPORT_ERROR}"


def _imported_names(tree):
    """Resolve the names that the server module imports from http.server."""
    namespace = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.module != "http.server":
            continue
        module = importlib.import_module(node.module)
        for alias in node.names:
            namespace[alias.asname or alias.name] = getattr(module, alias.name)
    return namespace


def _load_server_class():
    """Compile the server class that _run_http_server uses.

    The server module imports mlx.core, so it needs the Metal backend. The
    class is compiled from its own source, so the backlog is checked on a
    host without the backend.
    """
    tree = ast.parse(SOURCE.read_text())
    namespace = _imported_names(tree)

    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_run_http_server"
        ),
        None,
    )
    if function is None:
        raise AssertionError(f"_run_http_server is not in {SOURCE}")

    names = [arg.arg for arg in function.args.posonlyargs + function.args.args]
    defaults = function.args.defaults
    server_class = dict(zip(names[len(names) - len(defaults) :], defaults)).get(
        "server_class"
    )
    if not isinstance(server_class, ast.Name):
        raise AssertionError(
            "the server_class default of _run_http_server is not a name"
        )

    class_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == server_class.id
        ),
        None,
    )
    if class_node is not None:
        module = ast.Module(body=[class_node], type_ignores=[])
        ast.fix_missing_locations(module)
        exec(compile(module, str(SOURCE), "exec"), namespace)
    elif server_class.id not in namespace:
        raise AssertionError(f"{server_class.id} is not in {SOURCE}")
    return namespace[server_class.id]


class TestServerRequestQueue(unittest.TestCase):
    def test_server_class_has_a_large_backlog(self):
        server_class = _load_server_class()
        self.assertTrue(issubclass(server_class, ThreadingHTTPServer))
        self.assertGreaterEqual(server_class.request_queue_size, MIN_REQUEST_QUEUE_SIZE)

    def test_server_class_beats_the_standard_library_backlog(self):
        # The standard library backlog of 5 resets connections under load.
        server_class = _load_server_class()
        self.assertGreater(
            server_class.request_queue_size, ThreadingHTTPServer.request_queue_size
        )


class TestServerRequestQueueOnDevice(unittest.TestCase):
    """Checks that import the server module and need the Metal backend."""

    @unittest.skipUnless(IMPORT_ERROR is None, METAL_REASON)
    def test_server_class_of_run_http_server_has_a_large_backlog(self):
        server_class = (
            inspect.signature(mlx_lm_server._run_http_server)
            .parameters["server_class"]
            .default
        )
        self.assertGreaterEqual(server_class.request_queue_size, MIN_REQUEST_QUEUE_SIZE)


if __name__ == "__main__":
    unittest.main()
