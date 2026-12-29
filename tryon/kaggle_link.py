"""Sends work to a Kaggle notebook that stays open, and brings the answer back. For demos; Kaggle runs kaggle_gpu_cell.py.

The address is Kaggle's own: in the notebook, Run > Kaggle Jupyter Server > "VSCode Compatible URL". It belongs to that session only and
opens the notebook to anyone who has it, so it is kept on this computer (tryon-data/kaggle-link.json) and never shown again in full.

A job is a small file the notebook watches for; the answer is a file this program waits for. Any number of trips is possible.
"""
import base64
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from email.utils import parsedate_to_datetime
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import numpy as np

SAVED = Path(__file__).resolve().parents[1] / "tryon-data" / "kaggle-link.json"
FOLDERS = ("tryon-bridge", "working/tryon-bridge", "kaggle/working/tryon-bridge")     # the notebook's folder, seen from where its server starts
SILENT_S = 40           # no sign of life for this long: the cell is not running
WAIT_S = 150            # longest wait for one answer


PLAIN = {"body": "read the body in this photo", "cutout": "cut out this necklace"}


class NoAnswer(Exception):
    """Kaggle could not do the job. The message says why, in words fit for the user."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Link:
    def __init__(self, address):
        parts = urlparse(address.strip())
        test = os.environ.get("TRYON_KAGGLE_TEST") == "1" and parts.hostname == "127.0.0.1"       # a stand-in on this computer
        host = parts.hostname or ""
        if not test and not (parts.scheme == "https" and (host.endswith(".kaggle.net") or host.endswith(".kaggle.com"))):
            raise NoAnswer("this is not a Kaggle address; copy the VSCode Compatible URL from Run > Kaggle Jupyter Server")
        self.address, self.token = address.strip(), parse_qs(parts.query).get("token", [""])[0]
        path = parts.path.rstrip("/")
        for tail in ("/tree", "/lab"):
            path = path.removesuffix(tail)
        self.base, self.folder, self.cookies = f"{parts.scheme}://{parts.netloc}{path}", None, CookieJar()
        self.open = urllib.request.build_opener(NoRedirect, urllib.request.HTTPCookieProcessor(self.cookies)).open

    def call(self, method, path, body=None, timeout=20):
        """One request. Returns (status, answer, the server's clock)."""
        ask = urllib.request.Request(f"{self.base}/{path}", method=method, data=None if body is None else json.dumps(body).encode())
        ask.add_header("Content-Type", "application/json")
        if self.token:
            ask.add_header("Authorization", f"token {self.token}")
        for cookie in self.cookies:
            if cookie.name == "_xsrf":
                ask.add_header("X-XSRFToken", cookie.value)
        try:
            with self.open(ask, timeout=timeout) as reply:
                status, data, head = reply.status, reply.read(), reply.headers
        except urllib.error.HTTPError as reply:
            status, data, head = reply.code, reply.read(), reply.headers
        except (OSError, ValueError):
            raise NoAnswer("Kaggle cannot be reached; check the internet connection and that the notebook session is still on") from None
        try:
            now = parsedate_to_datetime(head["Date"]).timestamp()
        except (TypeError, ValueError):
            now = time.time()
        try:
            return status, json.loads(data) if data else {}, now
        except ValueError:                   # a web page instead of data: a sign-in page or an ended session
            return (status if status >= 400 else 401), {}, now

    def read(self, name, folder=None):
        """A file's bytes, or None when it is not there (yet)."""
        status, got, now = self.call("GET", f"api/contents/{quote(f'{folder or self.folder}/{name}')}?type=file&format=base64&content=1")
        if status == 404:
            return None, now
        if status != 200:
            raise NoAnswer("Kaggle refused the connection; the session may have ended. Copy a new address from the notebook")
        return base64.b64decode(got["content"]), now

    def write(self, name, data):
        body = {"type": "file", "format": "base64", "content": base64.b64encode(data).decode()}
        path = f"api/contents/{quote(f'{self.folder}/{name}')}"
        status, _, _ = self.call("PUT", path, body, timeout=60)
        if status == 403:                    # some servers first hand out a cookie that must come back with every change
            self.call("GET", "tree")
            status, _, _ = self.call("PUT", path, body, timeout=60)
        if status not in (200, 201):
            raise NoAnswer(f"Kaggle did not accept the photo (code {status})")

    def delete(self, name):
        try:
            self.call("DELETE", f"api/contents/{quote(f'{self.folder}/{name}')}")
        except NoAnswer:
            pass

    def state(self):
        """What the notebook's cell says about itself. Raises NoAnswer when it is not ready for work."""
        seen = None
        for folder in ([self.folder] if self.folder else FOLDERS):
            seen, now = self.read("status.json", folder)
            if seen:
                break
        self.folder = folder if seen else None
        if not seen:
            raise NoAnswer("connected to Kaggle, but the try-on cell is not running there yet; run it and wait for READY")
        said = json.loads(seen)
        if said.get("state") == "stopped" or now - said["time"] > SILENT_S:
            raise NoAnswer("the try-on cell on Kaggle has stopped; run it again")
        if said["state"] == "loading":
            raise NoAnswer("Kaggle is still loading the model; wait for READY in the notebook")
        return said

    def job(self, task, files, details, wait=WAIT_S):
        """Send files and details, wait, and return the answer's arrays."""
        if task not in self.state().get("tasks", ["body"]):          # a cell from before the cut-out step does not list its tasks
            raise NoAnswer(f"the cell running on Kaggle cannot {PLAIN.get(task, task)}; stop it, paste the newest kaggle_gpu_cell.py and run it again")
        name, began = uuid.uuid4().hex, time.time()
        sent = {f"in/{name}-{k}": v for k, v in files.items()}
        try:
            for path, data in sent.items():
                self.write(path, data)
            self.write(f"in/{name}.json", json.dumps({"task": task, "files": [p[3:] for p in sent], **details}).encode())     # last: this starts the work
            looked = time.time()
            while time.time() - began < wait:
                data, _ = self.read(f"out/{name}.npz")
                if data:
                    with np.load(io.BytesIO(data), allow_pickle=False) as z:
                        got = {k: z[k] for k in z.files}
                    if "error" in got:
                        raise NoAnswer(f"Kaggle could not {PLAIN.get(task, task)}; the notebook shows why")
                    return got
                if time.time() - looked > 10:
                    self.state()
                    looked = time.time()
                time.sleep(0.4)
            raise NoAnswer("Kaggle took too long to answer")
        finally:                             # the photo does not stay on Kaggle
            if self.folder:
                for path in (*sent, f"in/{name}.json", f"out/{name}.npz"):
                    self.delete(path)


_link, _lock = None, threading.Lock()


def connect(address):
    """Check a new address and keep it. Returns what the notebook says."""
    global _link
    link = Link(address)
    try:
        said = link.state()
    except NoAnswer:
        if link.folder is None and link.call("GET", "api/contents?content=0")[0] != 200:
            raise NoAnswer("Kaggle refused this address; copy a new one from the notebook, with its session on") from None
        with _lock:
            _link = link                     # right address, cell not ready yet: it can be started now
        SAVED.write_text(json.dumps({"address": link.address}))
        raise
    with _lock:
        _link = link
    SAVED.write_text(json.dumps({"address": link.address}))
    return said


def disconnect():
    global _link
    with _lock:
        _link = None
    SAVED.unlink(missing_ok=True)


def current():
    """The connection in use, also after this program was restarted; None without one."""
    global _link
    with _lock:
        if _link is None and SAVED.exists():
            try:
                _link = Link(json.loads(SAVED.read_text())["address"])
            except (NoAnswer, ValueError, KeyError):
                return None
        return _link


def status():
    link = current()
    if link is None:
        return {"linked": False, "ready": False, "tasks": [], "text": ""}
    try:
        said = link.state()
        return {"linked": True, "ready": True, "tasks": said.get("tasks", ["body"]), "text": f"{said.get('gpu', 'GPU')}, {said.get('done', 0)} photos done"}
    except NoAnswer as reason:
        return {"linked": True, "ready": False, "tasks": [], "text": str(reason)}
