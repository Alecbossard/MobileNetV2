"""Send ABO examples to the local scoring service and measure batch latency."""

import argparse
import base64
import json
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter

import httpx

from catalog.api import MAX_BATCH_SIZE

WARMUP_REQUESTS = 3


def load_test_rows(root: Path) -> list[dict]:
    with (root / "manifest.jsonl").open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    return sorted((row for row in rows if row["split"] == "test"), key=lambda row: row["id"])


def to_listing(row: dict, root: Path) -> dict:
    return {
        "id": row["id"],
        "title": row.get("title"),
        "attributes": row.get("attributes"),
        "image_base64": base64.b64encode((root / row["image"]).read_bytes()).decode("ascii") if row.get("image") else None,
    }


def rank_batch(client: httpx.Client, listings: list[dict]) -> dict:
    response = client.post("/score", json={"listings": listings})
    if not response.is_success:
        raise RuntimeError(f"POST /score returned {response.status_code}: {response.text}")
    ranking = response.json()
    if {entry["id"] for entry in ranking["ranked"]} != {listing["id"] for listing in listings}:
        raise RuntimeError("The API returned a different set of listing IDs")
    return ranking


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def run_demo(root: Path, url: str, batch_sizes: list[int], repetitions: int) -> dict:
    rows = load_test_rows(root)
    distinct_images = {}
    for row in rows:
        if row.get("image") and row.get("title") and row.get("attributes"):
            distinct_images.setdefault(row["image"], row)
    latency_rows = list(distinct_images.values())
    if len(latency_rows) < max(batch_sizes):
        raise ValueError(f"Need at least {max(batch_sizes)} complete test listings with distinct images")

    by_kind = {}
    for row in rows:
        by_kind.setdefault(row["kind"], row)
    inputs = [to_listing(row, root) for row in by_kind.values()]
    labels = {
        row["id"]: {"kind": row["kind"], "label": row["label"], "missing": None}
        for row in by_kind.values()
    }
    for index, field in enumerate(("image_base64", "title", "attributes")):
        original = inputs[index % len(by_kind)]
        listing_id = f"demo-missing-{field}"
        inputs.append({**original, "id": listing_id, field: None})
        labels[listing_id] = {**labels[original["id"]], "source_id": original["id"], "missing": field}

    timings = []
    with httpx.Client(base_url=url, timeout=60, trust_env=False) as client:
        health = client.get("/health")
        health.raise_for_status()
        demo = rank_batch(client, inputs)
        for batch_size in batch_sizes:
            batch = [to_listing(row, root) for row in latency_rows[:batch_size]]
            for _ in range(WARMUP_REQUESTS):
                rank_batch(client, batch)
            elapsed_ms = []
            for _ in range(repetitions):
                start = perf_counter()
                rank_batch(client, batch)
                elapsed_ms.append((perf_counter() - start) * 1000)
            timings.append({
                "batch_size": batch_size,
                "median_ms": round(statistics.median(elapsed_ms), 3),
                "p95_ms": round(statistics.quantiles(elapsed_ms, n=100, method="inclusive")[94], 3),
                "samples_ms": [round(value, 3) for value in elapsed_ms],
            })

    return {
        "model": demo["model"],
        "machine": {
            "os": platform.platform(),
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "latency_protocol": {
            "scope": "Sequential localhost HTTP round trips on complete listings with distinct image paths, including JSON encode/decode and server scoring. Images are read and base64-encoded before timing.",
            "warmup_requests_per_batch": WARMUP_REQUESTS,
            "requests_per_batch": repetitions,
            "percentile_method": "inclusive linear interpolation",
        },
        "latencies": timings,
        "ranking": [{**entry, **labels[entry["id"]]} for entry in demo["ranked"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/catalog"))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/api_demo.json"))
    args = parser.parse_args()
    if args.repetitions < 2 or any(size < 1 or size > MAX_BATCH_SIZE for size in args.batch_sizes):
        parser.error(f"provide at least two repetitions and batch sizes between 1 and {MAX_BATCH_SIZE}")

    result = run_demo(args.root, args.url, args.batch_sizes, args.repetitions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Model {result['model']}")
    for entry in result["ranking"]:
        missing = f", missing {entry['missing']}" if entry["missing"] else ""
        print(f"{entry['rank']:>2} {entry['id']}  {entry['score']:.4f}  ({entry['kind']}{missing})")
    for timing in result["latencies"]:
        print(f"Batch {timing['batch_size']:>2}  median {timing['median_ms']:.3f} ms  p95 {timing['p95_ms']:.3f} ms")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
