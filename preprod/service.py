"""Per-process service identity and aggregate score telemetry."""

from collections import deque
from dataclasses import dataclass
import logging
import os
from statistics import median, quantiles
from threading import Lock
from time import perf_counter

from starlette.responses import JSONResponse


@dataclass(frozen=True)
class ServiceIdentity:
    replica: str
    release: str
    bundle_sha256: str
    release_sha256: str
    runtime_profile: dict[str, int]

    def as_dict(self):
        return {
            "replica": self.replica,
            "release": self.release,
            "bundle_sha256": self.bundle_sha256,
            "release_sha256": self.release_sha256,
            "runtime_profile": self.runtime_profile,
            "pid": os.getpid(),
        }

    def headers(self):
        return {"X-Catalog-Release": self.release, "X-Catalog-Replica": self.replica}


class ServiceTelemetry:
    def __init__(self):
        self._lock = Lock()
        self._latencies = deque(maxlen=4096)
        self._start = perf_counter()
        self._success_requests = 0
        self._client_errors = 0
        self._server_errors = 0
        self._successful_listings = 0

    def record(self, status_code, listings, elapsed_ms):
        with self._lock:
            if status_code < 400:
                self._success_requests += 1
                self._successful_listings += listings
            elif status_code < 500:
                self._client_errors += 1
            else:
                self._server_errors += 1
            self._latencies.append(elapsed_ms)

    def snapshot(self):
        with self._lock:
            elapsed = max(perf_counter() - self._start, 1e-9)
            latencies = tuple(self._latencies)
            requests = self._success_requests + self._client_errors + self._server_errors
            p95 = quantiles(latencies, n=20, method="inclusive")[-1] if len(latencies) > 1 else next(iter(latencies), None)
            return {
                "requests": requests,
                "success_requests": self._success_requests,
                "client_errors": self._client_errors,
                "server_errors": self._server_errors,
                "successful_listings": self._successful_listings,
                "uptime_seconds": elapsed,
                "requests_per_second": requests / elapsed,
                "listings_per_second": self._successful_listings / elapsed,
                "latency_median_ms": median(latencies) if latencies else None,
                "latency_p95_ms": p95,
                "latency_window_requests": len(latencies),
            }


def instrument(app, identity, model):
    telemetry = ServiceTelemetry()

    @app.middleware("http")
    async def observe(request, call_next):
        start = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logging.getLogger("uvicorn.error").exception("Unhandled catalog request failure")
            response = JSONResponse({"detail": "catalog scoring failed"}, status_code=500)
        response.headers.update(identity.headers())
        if request.method == "POST" and request.url.path == "/score":
            telemetry.record(response.status_code, getattr(request.state, "listings", 0), (perf_counter() - start) * 1000)
        return response

    @app.get("/ready")
    def ready():
        return {"status": "ready", "model": model, **identity.as_dict()}

    @app.get("/version")
    def version():
        return {"model": model, **identity.as_dict()}

    @app.get("/metrics")
    def metrics():
        return {"model": model, **identity.as_dict(), **telemetry.snapshot()}
