#!/usr/bin/env python3
"""tools/tps/server.py - serves the live TPS dashboard (stdlib only, localhost).

  make tps            # -> http://127.0.0.1:8787
  TPS_PORT=9000 python3 tools/tps/server.py

GET /            the dashboard (index.html)
GET /api/runs    all records of runs.jsonl as a JSON array
GET /api/live    live.json (the job in flight + streaming lines), {"running":false} if none
GET /api/models  models.json (models, configs, metric labels, host)
"""
import http.server, json, os, sys
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TPS_PORT", "8787"))

class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=HERE, **k)
    def log_message(self, *a): pass
    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/api/runs":
            out = []
            try:
                with open(os.path.join(HERE, "runs.jsonl")) as f:
                    for ln in f:
                        ln = ln.strip()
                        if ln:
                            try: out.append(json.loads(ln))
                            except Exception: pass
            except FileNotFoundError: pass
            return self._json(out)
        if p == "/api/live":
            try: return self._json(json.load(open(os.path.join(HERE, "live.json"))))
            except Exception: return self._json({"running": False})
        if p == "/api/models":
            return self._json(json.load(open(os.path.join(HERE, "models.json"))))
        if p == "/": self.path = "/index.html"
        return super().do_GET()

if __name__ == "__main__":
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"nomnom TPS dashboard: http://127.0.0.1:{PORT}  (Ctrl-C to stop)", flush=True)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
