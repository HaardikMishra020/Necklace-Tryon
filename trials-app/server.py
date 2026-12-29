"""Try-on Trials Manager: a local-only experiment log. Run:  python server.py"""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent / "experiments"
DATA = Path(os.environ.get("VTON_DATA", ROOT / "data"))
IMAGES = DATA / "images"
PORT = int(os.environ.get("VTON_PORT", "8765"))
KINDS = {"cases", "prompts", "runs", "composites", "boxes"}
TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_BYTES = 50 * 1024 * 1024

IMAGES.mkdir(parents=True, exist_ok=True)


def db():
    con = sqlite3.connect(DATA / "trials.db")
    con.execute("CREATE TABLE IF NOT EXISTS records"
                "(kind TEXT, id INTEGER, body TEXT, PRIMARY KEY(kind, id))")
    return con


def all_records():
    con = db()
    out = {k: [] for k in KINDS}
    for kind, rid, body in con.execute("SELECT kind, id, body FROM records ORDER BY id"):
        out[kind].append({**json.loads(body), "id": rid})
    con.close()
    return out


def save(kind, record):
    con = db()
    with con:
        rid = record.pop("id", None)
        if not rid:
            rid = con.execute("SELECT COALESCE(MAX(id),0)+1 FROM records WHERE kind=?", (kind,)).fetchone()[0]
        con.execute("REPLACE INTO records VALUES(?,?,?)", (kind, rid, json.dumps(record)))
    con.close()
    return rid


def composite(req):
    """Run composite/place_necklace.py on two stored images and keep the results."""
    def image(name):
        path = IMAGES / Path(str(name)).name
        if not path.is_file():
            raise ValueError("choose both images first")
        return str(path.resolve())

    def points(value):
        return [[float(x), float(y)] for x, y in value]

    cfg = {"portrait": image(req["portrait"]), "necklace": image(req["necklace"]),
           "guide": image(req["guide"]) if req.get("guide") else None,
           "neck_box": [int(v) for v in req["neck_box"]],
           "necklace_curve_size": float(req["necklace_width"]),
           "necklace_curve": points(req["necklace_curve"]),
           "neck_curve_size": int(req["neck_box"][2] - req["neck_box"][0]),
           "neck_curve": points(req["neck_curve"]),
           "hidden_areas": [points(p) for p in req.get("hidden_areas", [])]}
    for key in ("size", "match_guide_colour", "shadow", "hair_darkness", "hair_limit", "end_fade"):
        cfg[key] = float(req[key])
    for key in ("end_shade", "side_narrow", "soften", "grain"):   # optional finishing
        cfg[key] = float(req.get(key, 0))
    cfg["pixel_scale"] = float(req.get("pixel_scale", 0))
    cfg["min_brightness"] = float(req.get("min_brightness", 40))
    cfg["keep_red"] = bool(req.get("keep_red"))
    if req.get("pendant"):
        cfg["pendant"] = points(req["pendant"])
    if req.get("fine_chain"):
        cfg.update(keep_pieces=1500, fill_holes=300)
    script = EXPERIMENTS / "composite" / "place_necklace.py"
    python = EXPERIMENTS / "composite" / ".venv" / "Scripts" / "python.exe"
    with tempfile.TemporaryDirectory() as tmp:
        settings = Path(tmp) / "settings.json"
        settings.write_text(json.dumps(cfg))
        run = subprocess.run([str(python) if python.exists() else sys.executable,
                              str(script), str(settings), tmp],
                             capture_output=True, text=True, timeout=600)
        if run.returncode:
            raise ValueError((run.stderr.strip().splitlines() or ["composite failed"])[-1])
        out = {}
        for key, file in (("output", "full-portrait.jpg"), ("closeup", "closeup.png"), ("cutout", "cutout.png")):
            out[key] = uuid.uuid4().hex[:12] + Path(file).suffix
            (IMAGES / out[key]).write_bytes((Path(tmp) / file).read_bytes())
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        # Refuse requests addressed to any other host name (DNS rebinding).
        return self.headers.get("Host", "") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "forbidden"})
        path = urlparse(self.path).path
        if path == "/":
            return self.reply(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/composite.js":
            return self.reply(200, (ROOT / "composite.js").read_bytes(), "text/javascript; charset=utf-8")
        if path == "/boxes.js":
            return self.reply(200, (ROOT / "boxes.js").read_bytes(), "text/javascript; charset=utf-8")
        if path.startswith("/crops/"):   # the test crops shown in the Boxes tab
            file = EXPERIMENTS / "next-try" / "stage1" / Path(path).name
            if file.is_file() and file.name.endswith("-crop.jpg"):
                return self.reply(200, file.read_bytes(), "image/jpeg")
        if path == "/api/data":
            return self.reply(200, all_records())
        if path.startswith("/images/"):
            file = IMAGES / Path(path).name
            if file.is_file() and file.suffix in TYPES:
                return self.reply(200, file.read_bytes(), TYPES[file.suffix])
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        # The custom header blocks other websites from writing into your log.
        if not self.local() or self.headers.get("X-App") != "1":
            return self.reply(403, {"error": "forbidden"})
        url = urlparse(self.path)
        size = int(self.headers.get("Content-Length", 0))
        if size > MAX_BYTES:
            return self.reply(413, {"error": "file too large"})
        body = self.rfile.read(size)
        if url.path == "/api/upload":
            suffix = Path(parse_qs(url.query).get("name", [""])[0]).suffix.lower()
            if suffix not in TYPES:
                return self.reply(400, {"error": "use a png, jpg or webp image"})
            name = uuid.uuid4().hex[:12] + suffix
            (IMAGES / name).write_bytes(body)
            return self.reply(200, {"file": name})
        if url.path == "/api/composite":
            try:
                return self.reply(200, composite(json.loads(body)))
            except (ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as err:
                return self.reply(400, {"error": str(err)})
        kind = url.path.removeprefix("/api/save/")
        if kind in KINDS:
            return self.reply(200, {"id": save(kind, json.loads(body))})
        if url.path == "/api/delete":
            req = json.loads(body)
            kind = "composites" if req.get("kind") == "composites" else "runs"
            con = db()
            with con:
                con.execute("DELETE FROM records WHERE kind=? AND id=?", (kind, req["id"]))
            con.close()
            return self.reply(200, {"ok": True})
        self.reply(404, {"error": "not found"})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"Running at {url}   (data in {DATA})   Ctrl+C to stop")
    if not os.environ.get("VTON_NO_BROWSER"):
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
