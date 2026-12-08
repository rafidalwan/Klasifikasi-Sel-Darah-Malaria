"""Flask server for the screening MVP.

Run:  python -m app.server        (then open http://127.0.0.1:8000)

Configuration (environment variables):
  MODEL_DIR               default models/malaria-cnn-1.0.0
  MAX_UPLOAD_MB           default 5
  RATE_LIMIT_PER_MIN      default 30 analyses per client per minute
  UNINFECTED_MAX_SCORE    override threshold from the model card
  PARASITIZED_MIN_SCORE   override threshold from the model card
  DEMO_SAMPLES            1/0, serve example images from the test split (default 1)
  OPS_LOG                 default logs/operational.jsonl ("" disables file logging)
  HOST / PORT             default 127.0.0.1 / 8000

Privacy: uploads are read from the request body into memory, classified and discarded.
Nothing about the image (bytes, filename, client IP) is written to disk or logs.
"""
import json
import os
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from app.inference import Classifier, InputError, decode_image

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
SAMPLES = Path(__file__).resolve().parent / "samples"


def _env_float(name):
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else None


class RateLimiter:
    """Sliding-window limiter, in memory.
    shortcut: per-process only; put a shared limiter (reverse proxy / Redis) in front for multi-worker deploys."""

    def __init__(self, per_minute: int):
        self.per_minute, self.hits, self.lock = per_minute, defaultdict(deque), threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False, int(60 - (now - q[0])) + 1
            q.append(now)
            return True, 0


class OpsMetrics:
    """Operational metrics only: outcome + latency. No image data, filenames or IPs."""

    def __init__(self, log_path: str | None):
        self.lock = threading.Lock()
        self.outcomes = Counter()
        self.latencies = deque(maxlen=2000)
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, outcome: str, status: int, total_ms: float, model_version: str, inference_ms=None):
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "request_id": uuid.uuid4().hex[:12], "outcome": outcome,
                 "http_status": status, "total_ms": round(total_ms, 2), "model_version": model_version}
        if inference_ms is not None:
            entry["inference_ms"] = round(inference_ms, 2)
        with self.lock:
            self.outcomes[outcome] += 1
            if status == 200:
                self.latencies.append(total_ms)
            if self.log_path:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")

    def summary(self):
        with self.lock:
            lat = sorted(self.latencies)
        pct = (lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 2)) if lat else (lambda q: None)
        return {"outcomes": dict(self.outcomes), "latency_ms": {"n": len(lat), "p50": pct(0.5), "p95": pct(0.95)}}


def create_app(classifier: Classifier | None = None, **overrides) -> Flask:
    cfg = {
        "MODEL_DIR": os.environ.get("MODEL_DIR", str(ROOT / "models" / "malaria-cnn-1.0.0")),
        "MAX_UPLOAD_MB": float(os.environ.get("MAX_UPLOAD_MB", 5)),
        "RATE_LIMIT_PER_MIN": int(os.environ.get("RATE_LIMIT_PER_MIN", 120)),
        "DEMO_SAMPLES": os.environ.get("DEMO_SAMPLES", "1") == "1",
        "OPS_LOG": os.environ.get("OPS_LOG", str(ROOT / "logs" / "operational.jsonl")),
    }
    cfg.update(overrides)

    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = int(cfg["MAX_UPLOAD_MB"] * 1024 * 1024)
    clf = classifier or Classifier(Path(cfg["MODEL_DIR"]), _env_float("UNINFECTED_MAX_SCORE"),
                                   _env_float("PARASITIZED_MIN_SCORE"))
    limiter = RateLimiter(cfg["RATE_LIMIT_PER_MIN"])
    ops = OpsMetrics(cfg["OPS_LOG"] or None)
    version = clf.card["version"]

    def fail(code, message, status, t0):
        ops.record(code, status, (time.perf_counter() - t0) * 1000, version)
        resp = jsonify({"error": {"code": code, "message": message}})
        resp.status_code = status
        return resp

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' blob: data:; "
                                                   "style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'")
        if request.path.startswith("/api/") and not request.path.endswith(".png"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/api/failures.png")
    def failures_png():
        reports_dir = ROOT / "reports"
        if not (reports_dir / "failures_test.png").exists():
            abort(404)
        return send_from_directory(reports_dir, "failures_test.png")

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/static/<path:name>")
    def static_files(name):
        return send_from_directory(STATIC, name)

    @app.get("/samples/<path:name>")
    def samples(name):
        if not cfg["DEMO_SAMPLES"]:
            abort(404)
        return send_from_directory(SAMPLES, name)

    @app.get("/api/config")
    def config():
        demo = []
        if cfg["DEMO_SAMPLES"] and (SAMPLES / "samples.json").exists():
            demo = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
        return jsonify({"max_upload_bytes": app.config["MAX_CONTENT_LENGTH"], "accepted": ["image/png", "image/jpeg"],
                        "demo_samples": demo, "model": clf.public_info()})

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "model_version": version})

    @app.get("/api/metrics")
    def metrics():
        return jsonify(ops.summary())

    @app.post("/api/analyze")
    def analyze():
        t0 = time.perf_counter()
        ok, retry = limiter.allow(request.remote_addr or "unknown")
        if not ok:
            resp = fail("rate_limited", f"Terlalu banyak permintaan. Coba lagi dalam {retry} detik.", 429, t0)
            resp.headers["Retry-After"] = str(retry)
            return resp
        try:
            img = decode_image(request.get_data(cache=False))
            result = clf.predict(img)
            img.close()
        except RequestEntityTooLarge:
            return too_large(None)
        except InputError as e:
            return fail(e.code, e.message, e.status, t0)
        except Exception:  # never return a stale/partial result
            app.logger.exception("inference failed")
            return fail("server_error", "Analisis gagal karena kesalahan layanan. Coba lagi beberapa saat.", 500, t0)
        total = (time.perf_counter() - t0) * 1000
        result["processing_ms"] = total
        ops.record(result["status"], 200, total, version, result["inference_ms"])
        return jsonify(result)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        mb = app.config["MAX_CONTENT_LENGTH"] / 1024 / 1024
        ops.record("too_large", 413, 0.0, version)
        return jsonify({"error": {"code": "too_large",
                                  "message": f"Ukuran berkas melebihi batas {mb:g} MB. Perkecil atau potong citra."}}), 413

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)), threaded=True)

