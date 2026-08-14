"""Lab server: web/ at the root, store/ under /store. Stdlib only.

Everything the UI shows is a pre-built JSON artifact. The store stays
read-only from here: the one write path, POST /api/upload, stages a video
under work/uploads/ and appends a queue entry - store/ itself is written only
by pipeline stages (./klab process, ./klab media). GET /api/uploads lists the
staged queue and any processed ids. Run `python3 -m lab.server` (or
./klab serve) and open the browser.
"""
import argparse
import json
import mimetypes
import os
import random
import re
import shutil
import string
import subprocess
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
STORE = ROOT / "store"
UPLOADS = ROOT / "work" / "uploads"
MAX_UPLOAD = 12 * 1024 ** 3          # 12 GiB
CHUNK = 1024 * 1024                  # stream-parse in 1 MiB pieces

mimetypes.add_type("application/javascript", ".js")

_queue_lock = threading.Lock()


class _Body:
    """counted reader over the request body; never reads past content-length"""

    def __init__(self, rfile, length):
        self.rfile = rfile
        self.left = length

    def read(self, n):
        n = min(n, self.left)
        if n <= 0:
            return b""
        data = self.rfile.read(n)
        self.left -= len(data)
        return data


def save_multipart_video(body, boundary, dest_dir):
    """stream the `video` file field straight to disk; (fname, nbytes)"""
    delim = b"--" + boundary
    marker = b"\r\n" + delim
    buf = body.read(CHUNK)
    i = buf.find(delim)
    if i < 0:
        raise ValueError("no multipart boundary in body")
    buf = buf[i + len(delim):]
    while True:
        while len(buf) < 4:
            more = body.read(CHUNK)
            if not more:
                raise ValueError("truncated multipart body")
            buf += more
        if buf.startswith(b"--"):
            raise ValueError('no file field named "video" in the upload')
        while b"\r\n\r\n" not in buf:
            more = body.read(CHUNK)
            if not more:
                raise ValueError("truncated multipart headers")
            buf += more
        head, buf = buf.split(b"\r\n\r\n", 1)
        disp = head.decode("latin-1", "replace")
        m_name = re.search(r'name="([^"]*)"', disp)
        m_file = re.search(r'filename="([^"]*)"', disp)
        wanted = (m_name and m_name.group(1) == "video"
                  and m_file and m_file.group(1))
        if wanted:
            raw = os.path.basename(m_file.group(1).replace("\\", "/"))
            stem, ext = os.path.splitext(raw)
            stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:80] or "upload"
            ext = re.sub(r"[^A-Za-z0-9.]", "", ext)[:8]
            fname = stem + ext
            dest = dest_dir / fname
            n = 0
            with open(dest, "wb") as f:
                while True:
                    j = buf.find(marker)
                    if j >= 0:
                        f.write(buf[:j])
                        n += j
                        return fname, n
                    keep = len(marker) + 2
                    if len(buf) > keep:
                        f.write(buf[:-keep])
                        n += len(buf) - keep
                        buf = buf[-keep:]
                    more = body.read(CHUNK)
                    if not more:
                        raise ValueError("truncated upload body")
                    buf += more
        # not the video field: skip to the next delimiter
        while True:
            j = buf.find(marker)
            if j >= 0:
                buf = buf[j + len(marker):]
                break
            keep = len(marker) + 2
            buf = buf[-keep:] if len(buf) > keep else buf
            more = body.read(CHUNK)
            if not more:
                raise ValueError("truncated multipart body")
            buf += more


def probe_video(path):
    """ffprobe when on PATH, magic-byte container sniff otherwise; None if
    the file is not recognisably video (unprobed fields stay null)"""
    fp = shutil.which("ffprobe")
    if fp:
        try:
            r = subprocess.run(
                [fp, "-v", "error", "-print_format", "json",
                 "-show_format", "-show_streams", str(path)],
                capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            r = None
        if r is None or r.returncode != 0:
            return None
        try:
            info = json.loads(r.stdout or b"{}")
        except ValueError:
            return None
        vstreams = [s for s in info.get("streams", [])
                    if s.get("codec_type") == "video"]
        if not vstreams:
            return None
        v = vstreams[0]
        fmt = info.get("format", {})
        dur = None
        if fmt.get("duration"):
            try:
                dur = round(float(fmt["duration"]), 3)
            except ValueError:
                pass
        fps = None
        fr = v.get("avg_frame_rate") or v.get("r_frame_rate") or ""
        if "/" in fr:
            a, b = fr.split("/", 1)
            try:
                if float(b):
                    fps = round(float(a) / float(b), 3)
            except ValueError:
                pass
        wh = None
        if v.get("width") and v.get("height"):
            wh = [int(v["width"]), int(v["height"])]
        container = (fmt.get("format_name") or "").split(",")[0] or None
        return {"container": container, "codec": v.get("codec_name"),
                "duration_s": dur, "wh": wh, "fps": fps}
    try:
        head = open(path, "rb").read(16)
    except OSError:
        return None
    if len(head) >= 12 and head[4:8] == b"ftyp":
        container = "mp4"
    elif head[:4] == b"\x1aE\xdf\xa3":
        container = "mkv"
    elif head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        container = "avi"
    else:
        return None
    return {"container": container, "codec": None,
            "duration_s": None, "wh": None, "fps": None}


def append_queue(entry):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    qf = UPLOADS / "queue.json"
    with _queue_lock:
        queue = []
        if qf.exists():
            try:
                queue = json.load(open(qf))
            except ValueError:
                queue = []
        queue.append(entry)
        tmp = qf.with_suffix(".json.tmp")
        json.dump(queue, open(tmp, "w"), indent=1)
        os.replace(tmp, qf)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass  # a browser dropping a keep-alive socket is routine, not an error

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/uploads":
            return self.send_uploads()
        if path in ("/", "/index.html"):
            return self.send_file(WEB / "index.html")
        if path.startswith("/store/"):
            return self.send_file(STORE / path[len("/store/"):])
        return self.send_file(WEB / path.lstrip("/"))

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/api/upload":
            return self.send_json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("content-length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return self.send_json(411, {"error": "content-length required"})
        if length > MAX_UPLOAD:
            return self.send_json(413, {"error": "upload exceeds the 12 GiB limit"})
        ctype = self.headers.get("content-type", "")
        m = re.search(r'boundary="?([^";,]+)"?', ctype)
        if "multipart/form-data" not in ctype or not m:
            return self.send_json(400, {"error": "expected multipart/form-data with a boundary"})
        uid = (datetime.fromtimestamp(time.time()).strftime("%Y%m%d-%H%M%S")
               + "-" + "".join(random.choices(string.ascii_lowercase + string.digits, k=4)))
        dest_dir = UPLOADS / uid
        dest_dir.mkdir(parents=True, exist_ok=True)
        body = _Body(self.rfile, length)
        try:
            fname, nbytes = save_multipart_video(body, m.group(1).encode(), dest_dir)
        except ValueError as e:
            shutil.rmtree(dest_dir, ignore_errors=True)
            return self.send_json(400, {"error": str(e)}, drain=body)
        info = probe_video(dest_dir / fname)
        if info is None:
            shutil.rmtree(dest_dir, ignore_errors=True)
            return self.send_json(
                400, {"error": "not a recognisable video file (mp4/mov, mkv/webm or avi)"},
                drain=body)
        entry = {"id": uid, "name": fname, "bytes": nbytes,
                 "container": info["container"], "codec": info["codec"],
                 "duration_s": info["duration_s"], "wh": info["wh"],
                 "fps": info["fps"],
                 "uploaded_at": datetime.fromtimestamp(time.time()).isoformat(timespec="seconds"),
                 "status": "staged"}
        append_queue(entry)
        return self.send_json(
            200, {"ok": True, "entry": entry,
                  "next": f"./klab process work/uploads/{uid}/{fname}"},
            drain=body)

    def send_uploads(self):
        queue = []
        qf = UPLOADS / "queue.json"
        if qf.exists():
            try:
                queue = json.load(open(qf))
            except ValueError:
                queue = []
        processed = []
        pf = STORE / "uploads" / "index.json"
        if pf.exists():
            try:
                processed = [e.get("id") for e in json.load(open(pf))]
            except ValueError:
                processed = []
        return self.send_json(200, {"queue": queue, "processed": processed})

    def send_json(self, code, obj, drain=None):
        if drain is not None:          # finish the request body before replying
            while drain.read(CHUNK):
                pass
        elif code >= 400:              # error before the body was read: the
            self.close_connection = True  # connection cannot be reused
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(body)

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
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # a <video> element aborting mid-body is routine, not an error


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
