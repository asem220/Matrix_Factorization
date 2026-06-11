"""Minimal web UI server for the Movie Recommender demo.

This module intentionally acts only as a thin HTTP adapter around the existing
recommendation function. It does not train models or alter inference logic.
"""

from __future__ import annotations

import json
import mimetypes
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import sys
from urllib.parse import parse_qs, urlparse


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
WEB_DIR = PROJECT_ROOT / "web"
METRICS_PATH = PROJECT_ROOT / "artifacts" / "reports" / "metrics.json"
PLOT_PATH = PROJECT_ROOT / "artifacts" / "plots" / "pmf_convergence.svg"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from movie_recommender.inference import recommend_for_user


class MovieRecommenderHandler(SimpleHTTPRequestHandler):
    """Serve the static frontend and lightweight JSON API endpoints."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def guess_type(self, path: str) -> str:
        """Return content types with UTF-8 for localized static assets."""
        suffix = Path(path).suffix.lower()
        if suffix == ".html":
            return "text/html; charset=utf-8"
        if suffix == ".css":
            return "text/css; charset=utf-8"
        if suffix == ".js":
            return "application/javascript; charset=utf-8"
        if suffix == ".svg":
            return "image/svg+xml"
        return super().guess_type(path)

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        if parsed_url.path == "/api/metrics":
            self._handle_metrics()
            return
        if parsed_url.path == "/api/recommendations":
            self._handle_recommendations(parsed_url.query)
            return
        if parsed_url.path == "/artifacts/plots/pmf_convergence.svg":
            self._serve_file(PLOT_PATH)
            return
        super().do_GET()

    def _handle_metrics(self) -> None:
        if not METRICS_PATH.exists():
            self._send_json({"error": f"Metrics file not found: {METRICS_PATH}"}, status=404)
            return
        with METRICS_PATH.open("r", encoding="utf-8") as metrics_file:
            self._send_json(json.load(metrics_file))

    def _handle_recommendations(self, query: str) -> None:
        params = parse_qs(query)
        try:
            user_id = int(params.get("user_id", [""])[0])
            model = params.get("model", ["pmf"])[0].lower()
            top_n = int(params.get("top_n", ["10"])[0])
        except ValueError:
            self._send_json({"error": "user_id and top_n must be valid integers."}, status=400)
            return

        if model not in {"pmf", "svd"}:
            self._send_json({"error": "model must be either 'pmf' or 'svd'."}, status=400)
            return
        if top_n < 1 or top_n > 50:
            self._send_json({"error": "top_n must be between 1 and 50."}, status=400)
            return

        try:
            recommendations = recommend_for_user(
                user_id=user_id,
                model=model,
                artifacts_dir=PROJECT_ROOT / "artifacts",
                processed_dir=PROJECT_ROOT / "data" / "processed",
                raw_dir=PROJECT_ROOT / "data" / "raw" / "ml-1m",
                top_n=top_n,
            )
        except (FileNotFoundError, ValueError) as error:
            self._send_json({"error": str(error)}, status=404)
            return

        self._send_json(
            {
                "user_id": user_id,
                "model": model.upper(),
                "top_n": top_n,
                "recommendations": recommendations.to_dict(orient="records"),
            }
        )

    def _serve_file(self, path: Path) -> None:
        if not path.exists():
            self.send_error(404, f"File not found: {path}")
            return

        content_type, _ = mimetypes.guess_type(path)
        self.send_response(200)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        with path.open("rb") as source:
            self.wfile.write(source.read())

    def _send_json(self, payload: dict, status: int = 200) -> None:
        response = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def main() -> None:
    """Run the local demo server."""
    host = "127.0.0.1"
    port = _find_available_port(host, start_port=8000)
    server = ThreadingHTTPServer((host, port), MovieRecommenderHandler)
    print(f"Movie Recommender UI: http://{host}:{port}")
    server.serve_forever()


def _find_available_port(host: str, start_port: int, attempts: int = 20) -> int:
    """Find an available local port for the demo server."""
    for port in range(start_port, start_port + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex((host, port)) != 0:
                return port
    raise RuntimeError(f"No available ports in range {start_port}-{start_port + attempts - 1}.")


if __name__ == "__main__":
    main()
