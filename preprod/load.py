"""Open-loop, fixed-arrival HTTP load generation for the local scoring replicas."""

import asyncio
import base64
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import time

import httpx
import psutil


ENDPOINTS = {"a": "http://127.0.0.1:8101", "b": "http://127.0.0.1:8102"}
SEED = 10596377
MIX = (1, 8, 8, 1)
PAYLOAD_COUNT = 128
TOTAL_TIMEOUT = 2.0
IN_FLIGHT_LIMIT = 128


@dataclass(frozen=True)
class Payload:
    body: bytes
    ids: frozenset[str]


def build_payloads(root: Path, seed=SEED):
    with (root / "manifest.jsonl").open(encoding="utf-8") as source:
        rows = [row for line in source if (row := json.loads(line))["split"] == "test"]
    if len(rows) < max(MIX):
        raise ValueError("The prepared ABO test partition has too few listings for the load mix.")
    images = {}
    for row in rows:
        path = row["image"]
        if path not in images:
            images[path] = base64.b64encode((root / path).read_bytes()).decode("ascii")
    rng = random.Random(seed)
    payloads = []
    for index in range(PAYLOAD_COUNT):
        listings = []
        for row in rng.sample(rows, MIX[index % len(MIX)]):
            listing = {key: row[key] for key in ("id", "title", "attributes")}
            listing["image_base64"] = images[row["image"]]
            listings.append(listing)
        body = json.dumps({"listings": listings}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        payloads.append(Payload(body, frozenset(listing["id"] for listing in listings)))
    return payloads


def workload_fingerprint(payloads):
    return hashlib.sha256(b"\n".join(payload.body for payload in payloads)).hexdigest()


def percentile(values, proportion):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * proportion
    lower = math.floor(index)
    upper = math.ceil(index)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower), 3)


def distribution(values):
    return {f"p{quantile}": percentile(values, quantile / 100) for quantile in (50, 95, 99)}


async def timer_sleep(seconds):
    # CPython 3.12 time.sleep uses a high-resolution waitable timer on Windows.
    await asyncio.to_thread(time.sleep, seconds)


async def wait_until(deadline, sleep=timer_sleep):
    while (remaining := deadline - time.perf_counter()) > 0:
        await sleep(remaining)


class JsonLines:
    def __init__(self, path):
        self.file = gzip.open(path, "wt", encoding="utf-8", compresslevel=3)

    def add(self, value):
        self.file.write(json.dumps(value, separators=(",", ":")) + "\n")

    def close(self):
        self.file.close()


class LoadRun:
    def __init__(self, payloads, raw, rate, duration, *, route=("a", "b"), endpoints=None):
        self.payloads = payloads
        self.raw = Path(raw)
        self.rate = rate
        self.duration = duration
        self.route = route
        self.endpoints = endpoints or ENDPOINTS
        self.rows = []
        self.samples = []
        self.events = []
        self.ready = {}
        self.drained = set()
        self.active_calls = Counter()
        self._replica_processes = {}
        self._inflight = set()
        self._peak = 0

    def elapsed(self):
        return time.perf_counter() - self.origin

    def event(self, name, **details):
        record = {"elapsed_s": round(self.elapsed(), 6), "event": name, **details}
        self.events.append(record)
        self.event_stream.add(record)
        print(f"[{record['elapsed_s']:.2f}s] {name}", flush=True)

    async def _probe_worker(self, client, replica):
        try:
            response = await client.get(self.endpoints[replica] + "/ready", timeout=0.25)
            if response.status_code == 200:
                identity = response.json()
                if identity.get("replica") == replica and identity.get("status") == "ready":
                    return identity
        except (httpx.HTTPError, ValueError):
            pass
        return None

    async def _readiness(self, client):
        while True:
            identities = await asyncio.gather(*(self._probe_worker(client, replica) for replica in self.route))
            for replica, identity in zip(self.route, identities, strict=True):
                previous = self.ready.get(replica)
                if previous != identity:
                    self.event("readiness", replica=replica, ready=bool(identity),
                               release=identity.get("release") if identity else None,
                               pid=identity.get("pid") if identity else None)
                self.ready[replica] = identity
            await asyncio.sleep(0.35)

    def _process_sample(self, process):
        with process.oneshot():
            memory = process.memory_info()
            return {"pid": process.pid, "cpu_pct": process.cpu_percent(),
                    "rss_mib": round(memory.rss / 1024**2, 2), "threads": process.num_threads()}

    async def _resources(self, client):
        count = 0
        while True:
            record = {"elapsed_s": round(self.elapsed(), 6),
                      "host_cpu_pct": psutil.cpu_percent(),
                      "host_available_mib": round(psutil.virtual_memory().available / 1024**2, 2),
                      "generator": self._process_sample(self._generator), "replicas": {}}
            for replica, identity in self.ready.copy().items():
                if not identity:
                    continue
                pid = int(identity["pid"])
                try:
                    if pid not in self._replica_processes:
                        self._replica_processes[pid] = psutil.Process(pid)
                    record["replicas"][replica] = {"release": identity["release"],
                                                   **self._process_sample(self._replica_processes[pid])}
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if count % 5 == 0:
                async def metrics(replica):
                    try:
                        response = await client.get(self.endpoints[replica] + "/metrics", timeout=0.25)
                        return response.json() if response.is_success else None
                    except (httpx.HTTPError, ValueError):
                        return None

                replicas = tuple(self.route)
                results = await asyncio.gather(*(metrics(replica) for replica in replicas))
                record["service_metrics"] = {key: value for key, value in zip(replicas, results) if value}
            self.resource_stream.add(record)
            self.samples.append(record)
            count += 1
            await asyncio.sleep(1)

    def _targets(self, index):
        preferred = self.route[index % len(self.route)]
        order = (preferred, *(replica for replica in self.route if replica != preferred))
        return sorted((replica for replica in order if replica not in self.drained),
                      key=lambda replica: self.ready.get(replica) is None)

    async def drain(self, replica):
        self.drained.add(replica)
        self.event("route_draining", replica=replica, outstanding=self.active_calls[replica])
        async with asyncio.timeout(TOTAL_TIMEOUT + 0.5):
            while self.active_calls[replica]:
                await asyncio.sleep(0.02)
        self.event("route_drained", replica=replica)

    def restore_route(self, replica):
        self.drained.remove(replica)
        self.event("route_restored", replica=replica)

    def _record(self, row):
        self.request_stream.add(row)
        self.rows.append(row)

    @staticmethod
    def _valid_response(response, payload):
        try:
            rows = response.json()["ranked"]
            return (len(rows) == len(payload.ids)
                    and {row["id"] for row in rows} == payload.ids
                    and [row["rank"] for row in rows] == list(range(1, len(rows) + 1))
                    and all(0 <= row["score"] <= 1 for row in rows))
        except (KeyError, TypeError, ValueError):
            return False

    async def _request(self, client, index, scheduled):
        dispatch = self.elapsed()
        payload = self.payloads[index % len(self.payloads)]
        attempts = []
        outcome = "deadline"
        release = None
        replica = None
        for target in self._targets(index):
            if target in self.drained:
                continue
            start = self.elapsed()
            remaining = TOTAL_TIMEOUT - (start - scheduled)
            if remaining <= 0:
                break
            attempt = {"replica": target, "started_s": round(start, 6)}
            self.active_calls[target] += 1
            try:
                async with asyncio.timeout(remaining):
                    response = await client.post(self.endpoints[target] + "/score", content=payload.body,
                                                 headers={"Content-Type": "application/json"})
                outcome = f"http_{response.status_code}"
                attempt["release"] = response.headers.get("X-Catalog-Release")
                actual_replica = response.headers.get("X-Catalog-Replica")
                if response.status_code == 200:
                    if actual_replica == target and attempt["release"] and self._valid_response(response, payload):
                        outcome = "ok"
                        release = attempt["release"]
                        replica = target
                    else:
                        outcome = "bad_response"
            except (TimeoutError, httpx.TimeoutException):
                outcome = "timeout"
            except httpx.TransportError as error:
                outcome = "transport"
                attempt["error"] = type(error).__name__
            finally:
                self.active_calls[target] -= 1
            attempt.update(outcome=outcome, latency_ms=round((self.elapsed() - start) * 1000, 3))
            attempts.append(attempt)
            if outcome not in {"transport", "http_502", "http_503", "http_504"}:
                break
        self._record({"index": index, "payload": index % len(self.payloads), "scheduled_s": round(scheduled, 6),
                      "dispatch_s": round(dispatch, 6), "end_s": round(self.elapsed(), 6),
                      "listings": len(payload.ids), "bytes": len(payload.body), "outcome": outcome,
                      "release": release, "replica": replica, "attempts": attempts})

    async def _schedule(self, client):
        # One arrival at each fixed offset, inclusive of the exact duration boundary.
        # Responses never shift subsequent arrivals. An overloaded generator records sheds.
        for index in range(math.floor(self.rate * self.duration) + 1):
            scheduled = index / self.rate
            await wait_until(self.origin + scheduled)
            if len(self._inflight) >= IN_FLIGHT_LIMIT:
                payload = self.payloads[index % len(self.payloads)]
                self._record({"index": index, "scheduled_s": round(scheduled, 6), "dispatch_s": None,
                              "end_s": round(self.elapsed(), 6), "listings": len(payload.ids),
                              "bytes": len(payload.body), "outcome": "generator_shed", "attempts": []})
                continue
            task = asyncio.create_task(self._request(client, index, scheduled))
            self._inflight.add(task)
            self._peak = max(self._peak, len(self._inflight))
            task.add_done_callback(self._inflight.discard)
        await asyncio.gather(*self._inflight)

    async def run(self, controller=None):
        self.raw.mkdir(parents=True, exist_ok=True)
        self.request_stream = JsonLines(self.raw / "requests.jsonl.gz")
        self.resource_stream = JsonLines(self.raw / "resources.jsonl.gz")
        self.event_stream = JsonLines(self.raw / "events.jsonl.gz")
        limits = httpx.Limits(max_connections=IN_FLIGHT_LIMIT, max_keepalive_connections=32)
        try:
            async with httpx.AsyncClient(limits=limits, timeout=None, trust_env=False) as score_client, \
                    httpx.AsyncClient(trust_env=False) as health_client:
                self._generator = psutil.Process()
                psutil.cpu_percent()
                self._generator.cpu_percent()
                await timer_sleep(0.002)
                await asyncio.gather(*(score_client.get(self.endpoints[replica] + "/ready", timeout=3)
                                       for replica in self.route))
                self.origin = time.perf_counter()
                monitors = [asyncio.create_task(self._readiness(health_client)),
                            asyncio.create_task(self._resources(health_client))]
                controller_task = asyncio.create_task(controller(self)) if controller else None
                try:
                    await self._schedule(score_client)
                    if controller_task:
                        await controller_task
                finally:
                    for task in monitors:
                        task.cancel()
                    await asyncio.gather(*monitors, return_exceptions=True)
                    if controller_task and not controller_task.done():
                        controller_task.cancel()
                        await asyncio.gather(controller_task, return_exceptions=True)
        finally:
            for stream in (self.request_stream, self.resource_stream, self.event_stream):
                stream.close()
        if len(self.rows) != math.floor(self.rate * self.duration) + 1:
            raise RuntimeError("Not every scheduled arrival generated a result record.")
        return self.summary()

    def summary(self):
        result = window_summary(self.rows, self.duration)
        result.update({"target_req_s": self.rate, "duration_s": self.duration, "route": self.route,
                       "peak_inflight": self._peak, "resources": summarize_resources(self.samples),
                       "timeline": self.events,
                       "windows": [{"start_s": start, "end_s": min(start + 300, self.duration),
                                    **window_summary([row for row in self.rows
                                                       if start <= row["scheduled_s"] < start + 300],
                                                      min(300, self.duration - start))}
                                   for start in range(0, int(self.duration), 300)]})
        return result


def window_summary(rows, duration):
    successes = [row for row in rows if row["outcome"] == "ok"]
    dispatches = [row["dispatch_s"] for row in rows if row["dispatch_s"] is not None]
    attempts = [attempt for row in rows for attempt in row["attempts"]]
    batch_totals = Counter(row["listings"] for row in rows)
    batch_latencies = defaultdict(list)
    for row in successes:
        batch_latencies[row["listings"]].append((row["end_s"] - row["scheduled_s"]) * 1000)
    by_batch = {}
    for size, request_count in sorted(batch_totals.items()):
        latencies = batch_latencies[size]
        by_batch[str(size)] = {"requests": request_count, "successes": len(latencies),
                               "latency_ms": distribution(latencies)}
    return {
        "requests": len(rows), "successes": len(successes),
        "success_pct": round(len(successes) * 100 / len(rows), 4) if rows else None,
        "offered_req_s": round(len(rows) / duration, 3), "successful_req_s": round(len(successes) / duration, 3),
        "offered_listings_s": round(sum(row["listings"] for row in rows) / duration, 3),
        "successful_listings_s": round(sum(row["listings"] for row in successes) / duration, 3),
        "dispatch_span_s": round(max(dispatches) - min(dispatches), 6) if dispatches else None,
        "latency_ms": distribution([(row["end_s"] - row["scheduled_s"]) * 1000 for row in successes]),
        "all_outcome_latency_ms": distribution([(row["end_s"] - row["scheduled_s"]) * 1000 for row in rows]),
        "scheduler_lag_ms": distribution([(row["dispatch_s"] - row["scheduled_s"]) * 1000
                                           for row in rows if row["dispatch_s"] is not None]),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "attempt_outcomes": dict(Counter(attempt["outcome"] for attempt in attempts)),
        "retried_requests": sum(len(row["attempts"]) > 1 for row in rows),
        "replica_successes": dict(Counter(row["replica"] for row in successes)),
        "release_successes": dict(Counter(row["release"] for row in successes)),
        "by_batch": by_batch,
    }


def summarize_resources(samples):
    by_process = defaultdict(list)
    for sample in samples:
        by_process["generator"].append(sample["generator"])
        for replica, process in sample["replicas"].items():
            by_process[f"{replica}/{process['release']}/{process['pid']}"].append(process)
    return {
        "samples": len(samples), "host_logical_cpus": psutil.cpu_count(),
        "host_cpu_pct": distribution([record["host_cpu_pct"] for record in samples[1:]]),
        "host_available_mib_min": min((record["host_available_mib"] for record in samples), default=None),
        "processes": {name: {"samples": len(records),
                             "cpu_pct_single_core_100": distribution([record["cpu_pct"] for record in records[1:]]),
                             "rss_mib_max": max(record["rss_mib"] for record in records),
                             "rss_mib_first": records[0]["rss_mib"], "rss_mib_last": records[-1]["rss_mib"],
                             "rss_mib_late_minus_early": round(median([record["rss_mib"] for record in records[-60:]])
                                                                   - median([record["rss_mib"] for record in records[:60]]), 2),
                             "threads_max": max(record["threads"] for record in records)}
                      for name, records in by_process.items()},
    }
