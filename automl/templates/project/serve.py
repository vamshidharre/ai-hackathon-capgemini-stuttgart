#!/usr/bin/env python
"""Optional zero-dependency HTTP endpoint (stdlib only).

    python serve.py --port 8000
    curl -s localhost:8000/predict -d '[{"col_a": "1", "col_b": "x"}]'
    curl -s localhost:8000/health
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as P  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok", "target": P.TARGET, "classes": P.METADATA["classes"]})
        self._send(404, {"error": "use GET /health or POST /predict"})

    def do_POST(self):
        if self.path != "/predict":
            return self._send(404, {"error": "use POST /predict"})
        try:
            records = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            df = pd.DataFrame(records if isinstance(records, list) else [records]).astype("str")
            out = P.predict(df, return_proba=False)
            self._send(200, out.to_dict(orient="records"))
        except Exception as e:  # schema errors -> 400 with message
            self._send(400, {"error": str(e)})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    P.load_model()
    print(f"serving on http://{a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
