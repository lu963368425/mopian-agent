"""A single model owner per host launcher. The socket lives in a private 0700 directory."""

import os
import resource
import socketserver
import sys
import threading
from concurrent.futures import TimeoutError

from .client import receive, send
from .engine import Engine


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(12)
        try:
            meta, raw = receive(self.request)
            task = self.server.engine.submit(meta, raw)
            try:
                out, data = task.result(timeout=40)
            except TimeoutError:
                task.cancel()
                raise
            if meta["op"] == "stats":
                out["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (
                    1024 if sys.platform == "darwin" else 1
                )
            send(self.request, out, data)
        except Exception:  # noqa: BLE001 - IPC must not expose inputs or model diagnostics
            try:
                send(self.request, {"error": True})
            except OSError:
                pass


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    request_queue_size = 16

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        super().process_request(request, address)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


def monitor():
    sys.stdin.buffer.read()
    os._exit(0)


if __name__ == "__main__":
    os.umask(0o077)
    threading.Thread(target=monitor, daemon=True).start()
    with Server(sys.argv[1], Handler) as server:
        server.slots = threading.BoundedSemaphore(12)
        server.engine = Engine(*map(int, sys.argv[2:])).start()
        server.serve_forever()
