"""Read-only server: web/ at the root, store/ under /store. Stdlib only.

Everything the UI shows is a pre-built JSON artifact; there is no API and no
mutation. Run `python3 -m lab.server` (or ./klab serve) and open the browser.
"""
import argparse
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
STORE = ROOT / "store"

mimetypes.add_type("application/javascript", ".js")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self.send_file(WEB / "index.html")
        if path.startswith("/store/"):
            return self.send_file(STORE / path[len("/store/"):])
        return self.send_file(WEB / path.lstrip("/"))

    def send_file(self, p: Path):
        try:
            p = p.resolve()
            if not (str(p).startswith(str(WEB.resolve())) or str(p).startswith(str(STORE.resolve()))):
                raise FileNotFoundError
            data = p.read_bytes()
        except (FileNotFoundError, IsADirectoryError, PermissionError):
            self.send_response(404)
            body = b'{"error": "not found"}'
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        cache = "max-age=86400" if p.suffix in (".png", ".jpg", ".mp4") else "no-store"
        self.send_header("cache-control", cache)
        self.end_headers()
        self.wfile.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8340)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"KINESIS Performance Lab · {url}")
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
