"""Stands in for Kaggle's Jupyter server on this computer: only the file part of its interface, with the same cookie rule. For tests."""
import base64, email.utils, json, sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
ROOT, PORT, PRE = Path(sys.argv[1]).resolve(), int(sys.argv[2]), "/k/123/secret/proxy"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def say(self, code, body=None, cookie=False):
        data = b"" if body is None else json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Length", str(len(data)))
        if cookie: self.send_header("Set-Cookie", "_xsrf=abc123; Path=/")
        self.end_headers(); self.wfile.write(data)
    def go(self):
        size = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(size); path = unquote(urlparse(self.path).path)
        if not path.startswith(PRE): return self.say(404, {"message": "wrong address"})
        path = path[len(PRE):]
        if path == "/tree": return self.say(200, {}, cookie=True)
        if not path.startswith("/api/contents"): return self.say(404, {})
        f = (ROOT / path[len("/api/contents"):].strip("/")).resolve()
        if ROOT not in (f, *f.parents): return self.say(403, {})
        if self.command == "GET":
            if f.is_dir(): return self.say(200, {"type": "directory", "content": None})
            if not f.is_file(): return self.say(404, {"message": "No such file"})
            return self.say(200, {"type": "file", "format": "base64", "content": base64.b64encode(f.read_bytes()).decode()})
        if self.headers.get("X-XSRFToken") != "abc123": return self.say(403, {"message": "'_xsrf' argument missing"})
        if self.command == "PUT": new = not f.exists(); f.write_bytes(base64.b64decode(json.loads(body)["content"])); return self.say(201 if new else 200, {"name": f.name})
        if self.command == "DELETE":
            if not f.exists(): return self.say(404, {})
            f.unlink(); return self.say(204)
    do_GET = do_PUT = do_DELETE = go
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
