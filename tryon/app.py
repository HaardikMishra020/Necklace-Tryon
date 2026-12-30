"""Local try-on page. Start it with tryon\\start.bat, then use http://localhost:8770

Only this computer can reach it. It runs one job at a time, at low priority.
"""
import ctypes
import json
import os
import re
import sys
import tempfile
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import kaggle_link  # noqa: E402
import pipeline  # noqa: E402
from pipeline import CannotUse  # noqa: E402

PORT = int(os.environ.get("TRYON_PORT", 8770))
BIGGEST = 40 * 1024 * 1024
LEAST_FREE_GB = 1.5
busy = threading.Lock()


def free_gb():
    """Free memory on Windows; None where it cannot be read."""
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]
    status = Status(length=ctypes.sizeof(Status))
    try:
        return status.free / 2 ** 30 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    except AttributeError:
        return None


def thumb(folder):
    """The cut-out on a plain ground, so a bad cut-out is easy to see."""
    file = folder / "thumb.jpg"
    if not file.exists() or file.stat().st_mtime < (folder / "product.png").stat().st_mtime:
        image = cv2.imread(str(folder / "product.png"), cv2.IMREAD_UNCHANGED)
        ys, xs = np.nonzero(image[..., 3] > 100)
        image = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        k = 380 / max(image.shape[:2])
        image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
        ground = np.full((420, 420, 3), (232, 229, 226), np.float32)
        h, w = image.shape[:2]
        y, x = (420 - h) // 2, (420 - w) // 2
        a = image[..., 3:] / 255
        ground[y:y + h, x:x + w] = ground[y:y + h, x:x + w] * (1 - a) + image[..., :3] * a
        cv2.imwrite(str(file), ground, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return file


def shelf():
    items = []
    for name in pipeline.prepared():
        folder = pipeline.NECKLACES / name
        info = json.loads((folder / "necklace.json").read_text())
        items.append({"name": name, "kind": info["kind"], "material": info["material"], "pendant": bool(info["pendant"]),
                      "warnings": info["warnings"], "version": int((folder / "product.png").stat().st_mtime)})
    return items


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, kind="application/json; charset=utf-8"):
        body = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def ours(self):
        """Refuse calls that other websites open in this browser try to make."""
        homes = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in homes and (origin is None or urlparse(origin).netloc in homes)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if not self.ours():
            return self.reply(403, {"error": "not allowed"})
        if path == "/":
            return self.reply(200, (HERE / "page" / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/necklaces":
            return self.reply(200, shelf())
        if path == "/api/kaggle":
            return self.reply(200, kaggle_link.status())
        found = re.fullmatch(r"/necklace/([a-z0-9-]+)\.jpg", path)
        if found and found[1] in pipeline.prepared():
            return self.reply(200, thumb(pipeline.NECKLACES / found[1]).read_bytes(), "image/jpeg")
        found = re.fullmatch(r"/result/([a-z0-9-]+)/full\.jpg", path)
        if found and (pipeline.RESULTS / found[1] / "full.jpg").is_file():
            return self.reply(200, (pipeline.RESULTS / found[1] / "full.jpg").read_bytes(), "image/jpeg")
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        ask = {k: v[0] for k, v in parse_qs(url.query).items()}
        size = int(self.headers.get("Content-Length") or 0)
        if not self.ours():
            self.close_connection = True
            return self.reply(403, {"error": "not allowed"})
        if size > BIGGEST:
            self.close_connection = True
            return self.reply(413, {"error": "This photo is larger than 40 MB. Use a smaller one."})
        photo = self.rfile.read(size)
        if url.path == "/api/kaggle":
            return self.reply(200, self.kaggle(photo))
        try:
            if url.path == "/api/necklaces/delete":
                with busy:                   # not while a necklace is being prepared or tried on
                    pipeline.delete(ask.get("name", ""))
                return self.reply(200, {"deleted": ask["name"]})
            if not photo:
                raise CannotUse("choose a photo first")
            self.reply(200, self.work(url.path, ask, photo))
        except CannotUse as reason:
            text = str(reason)
            self.reply(422, {"error": text[:1].upper() + text[1:] + ("" if text.endswith((".", "?")) else ".")})
        except FileExistsError as name:
            self.reply(409, {"error": f"There is already a necklace called {name}.", "exists": True})
        except Exception:                    # an unexpected fault: details go to the window, plain words to the page
            traceback.print_exc()
            self.reply(500, {"error": "Something went wrong with this photo. Try another one."})

    def kaggle(self, address):
        """Connect to the address sent, or disconnect when it is empty. The address itself is never sent back."""
        try:
            if address.strip():
                kaggle_link.connect(address.decode("utf-8", "replace"))
            else:
                kaggle_link.disconnect()
        except kaggle_link.NoAnswer as reason:
            return {**kaggle_link.status(), "error": str(reason)}
        return kaggle_link.status()

    def work(self, path, ask, photo):
        with tempfile.TemporaryDirectory() as tmp, busy:
            file = Path(tmp) / "photo"       # the uploaded photo itself is not kept
            file.write_bytes(photo)
            left = free_gb()
            if left is not None and left < LEAST_FREE_GB:
                raise CannotUse(f"the computer has only {left:.1f} GB of memory free; close some programs and try again")
            if path == "/api/necklaces":
                name = pipeline.short_name(ask.get("name", ""))
                if name in pipeline.prepared() and ask.get("replace") != "1":
                    raise FileExistsError(name)
                wide = None
                if ask.get("pendant"):
                    try:
                        wide = float(ask["pendant"])
                    except ValueError:
                        wide = 0
                    if not 3 <= wide <= 120:
                        raise CannotUse("the pendant's width must be between 3 and 120 mm")
                done = pipeline.prepare(file, name, wide)
                return {k: done[k] for k in ("name", "kind", "material", "pendant", "cut_out", "warnings", "seconds")}
            if path == "/api/tryon":
                length = None
                if ask.get("length"):
                    try:
                        length = float(ask["length"])
                    except ValueError:
                        length = 0
                    if not 30 <= length <= 90:
                        raise CannotUse("the chain length must be between 30 and 90 cm")
                done = pipeline.try_on(file, ask.get("necklace", ""), length)
                return {"image": f"/result/{Path(done['folder']).name}/full.jpg", "warnings": done["warnings"], "body": done["body"], "seconds": done["seconds_total"]}
            raise CannotUse("unknown request")


if __name__ == "__main__":
    for folder in (pipeline.NECKLACES, pipeline.PEOPLE, pipeline.RESULTS):
        folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":                      # below normal priority, so the computer stays usable
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess()), 0x4000)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    address = f"http://localhost:{PORT}"
    print(f"Try-on page: {address}\nClose this window to stop it.", flush=True)
    if not os.environ.get("TRYON_NO_BROWSER"):
        threading.Timer(0.5, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
