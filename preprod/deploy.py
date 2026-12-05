"""Prepare immutable private releases and control loopback score replicas."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

import httpx
import psutil


REPLICAS = {"a": 8101, "b": 8102}
PROFILES = {
    "v1": {"tf_intra_threads": 1, "tf_inter_threads": 1, "blas_threads": 1},
    "v2": {"tf_intra_threads": 2, "tf_inter_threads": 1, "blas_threads": 1},
}
DEFAULT_STATE = Path("data/preprod/deployment")
ORIGINAL_PROTOCOL = Path("results/protocol.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fingerprint(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def selected_files(directory):
    selection = read_json(directory / "selection.json")
    selected = selection["selected"]
    if selected != "concat":
        raise ValueError(f"Expected the existing validation-selected concat bundle, found {selected!r}")
    files = ("selection.json", "transforms.joblib", "encoder.weights.h5", f"{selected}.keras")
    file_hashes = {name: sha256(directory / name) for name in files}
    expected = selection["artifact_sha256"]
    if any(file_hashes[name] != expected.get(name) for name in files if name != "selection.json"):
        raise ValueError(f"Checkpoint hashes disagree with validation selection at {directory}")
    return selected, file_hashes


def prepare(source, state, original_protocol=None):
    selected, file_hashes = selected_files(source)
    if original_protocol is not None:
        frozen = read_json(original_protocol)
        if file_hashes["selection.json"] != frozen["selection_sha256"] or any(
            frozen["bundle_sha256"].get(name) != digest
            for name, digest in file_hashes.items() if name != "selection.json"
        ):
            raise ValueError(f"Serving artifacts disagree with the original frozen protocol at {original_protocol}")
    releases = {}
    for name, profile in PROFILES.items():
        destination = state / "releases" / name
        metadata = {"release": name, "model": selected, "bundle_sha256": fingerprint(file_hashes),
                    "files": file_hashes, "runtime_profile": profile}
        metadata["release_sha256"] = fingerprint(metadata)
        manifest = destination / "release.json"
        if manifest.exists():
            if read_json(manifest) != metadata:
                raise ValueError(f"Release {name} already exists with different contents")
        else:
            destination.mkdir(parents=True, exist_ok=True)
            for filename in file_hashes:
                shutil.copyfile(source / filename, destination / filename)
            write_json(manifest, metadata)
        releases[name] = verify_release(destination)
    write_json(state / "releases.json", releases)
    return releases


def verify_release(directory):
    metadata = read_json(directory / "release.json")
    expected_release = metadata["release_sha256"]
    unsigned = {key: value for key, value in metadata.items() if key != "release_sha256"}
    if fingerprint(unsigned) != expected_release:
        raise ValueError(f"Release manifest hash mismatch at {directory}")
    model, actual = selected_files(directory)
    if metadata["model"] != model or PROFILES.get(metadata["release"]) != metadata["runtime_profile"]:
        raise ValueError(f"Unexpected release identity or runtime profile at {directory}")
    if actual != metadata["files"] or fingerprint(actual) != metadata["bundle_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch at {directory}")
    return metadata


def runtime_environment(profile):
    return {
        "TF_NUM_INTRAOP_THREADS": str(profile["tf_intra_threads"]),
        "TF_NUM_INTEROP_THREADS": str(profile["tf_inter_threads"]),
        "OPENBLAS_NUM_THREADS": str(profile["blas_threads"]),
        "OMP_NUM_THREADS": str(profile["blas_threads"]),
        "MKL_NUM_THREADS": str(profile["blas_threads"]),
    }


def fetch(replica, endpoint="/ready"):
    try:
        with httpx.Client(timeout=1, trust_env=False) as client:
            response = client.get(f"http://127.0.0.1:{REPLICAS[replica]}{endpoint}")
            response.raise_for_status()
            return response.json()
    except (httpx.HTTPError, ValueError):
        return None


def port_open(replica):
    try:
        with socket.create_connection(("127.0.0.1", REPLICAS[replica]), timeout=0.25):
            return True
    except OSError:
        return False


def await_port(replica, *, opened, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if port_open(replica) == opened:
            return
        time.sleep(0.1)
    raise RuntimeError(f"Replica {replica} port did not become {'open' if opened else 'free'}")


def matches_release(ready, replica, metadata):
    return ready is not None and ready.get("replica") == replica and all(
        ready.get(key) == metadata[key] for key in ("release", "bundle_sha256", "release_sha256", "runtime_profile")
    )


def record_matches(record_path, ready):
    if not record_path.is_file():
        return False
    record = read_json(record_path)
    identity = ("pid", "replica", "release", "bundle_sha256", "release_sha256")
    return all(record.get(key) == ready.get(key) for key in identity)


def owned_pid(launcher_pid, server_pid):
    if launcher_pid == server_pid:
        return True
    try:
        return launcher_pid in {process.pid for process in psutil.Process(server_pid).parents()}
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def terminate_launch(process):
    if process.poll() is not None:
        return
    try:
        descendants = psutil.Process(process.pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        descendants = []
    for child in reversed(descendants):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.terminate()


def start(state, replica, release):
    directory = (state / "releases" / release).resolve()
    metadata = verify_release(directory)
    if metadata["release"] != release:
        raise ValueError(f"Release identity mismatch at {directory}")
    record_path = state / f"replica-{replica}.json"
    existing = fetch(replica)
    if existing is not None:
        if matches_release(existing, replica, metadata) and record_matches(record_path, existing):
            return existing
        raise RuntimeError(f"Replica {replica} already has a listener with different release or ownership")
    if port_open(replica):
        raise RuntimeError(f"Port {REPLICAS[replica]} is in use")

    logs = state / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{replica}-{release}-{time.time_ns()}.log"
    command = [sys.executable, "-m", "preprod.deploy", "serve", "--bundle", str(directory), "--replica", replica]
    environment = {**os.environ, **runtime_environment(metadata["runtime_profile"])}
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
               if os.name == "nt" else {"start_new_session": True})
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, **options)
    started = False
    try:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and process.poll() is None:
            ready = fetch(replica)
            if matches_release(ready, replica, metadata) and owned_pid(process.pid, ready["pid"]):
                write_json(record_path, {**ready, "launcher_pid": process.pid, "log": str(log_path)})
                started = True
                return ready
            time.sleep(0.15)
    finally:
        if not started:
            terminate_launch(process)
    raise RuntimeError(f"Replica {replica} failed to become ready. See {log_path}")


def stop(state, replica):
    record_path = state / f"replica-{replica}.json"
    ready = fetch(replica)
    if ready is None:
        if port_open(replica):
            raise RuntimeError(f"Cannot identify process listening on replica {replica}")
        record_path.unlink(missing_ok=True)
        return {"replica": replica, "status": "stopped"}
    if not record_matches(record_path, ready):
        raise RuntimeError(f"Process ownership check failed for replica {replica}")
    os.kill(ready["pid"], signal.SIGTERM)
    await_port(replica, opened=False)
    record_path.unlink()
    return {"replica": replica, "status": "stopped", "pid": ready["pid"], "release": ready["release"]}


def serve(directory, replica):
    metadata = verify_release(directory)
    profile = metadata["runtime_profile"]
    os.environ.update(runtime_environment(profile))

    from PIL import Image
    import tensorflow as tf
    import uvicorn

    from catalog.api import create_app
    from catalog.model import CatalogScorer
    from preprod.service import ServiceIdentity

    tf.config.threading.set_intra_op_parallelism_threads(profile["tf_intra_threads"])
    tf.config.threading.set_inter_op_parallelism_threads(profile["tf_inter_threads"])
    scorer = CatalogScorer(directory)
    warm_image = BytesIO()
    Image.new("RGB", (40, 40), "red").save(warm_image, format="PNG")
    scorer.score([{"image": warm_image.getvalue(), "title": "Red catalog mug", "attributes": {"color": "red"}}])
    identity = ServiceIdentity(replica, metadata["release"], metadata["bundle_sha256"],
                               metadata["release_sha256"], profile)
    uvicorn.run(create_app(scorer, identity=identity), host="127.0.0.1", port=REPLICAS[replica], access_log=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "start", "stop", "status"):
        action = actions.add_parser(name)
        action.add_argument("--state", type=Path, default=DEFAULT_STATE)
        if name == "prepare":
            action.add_argument("--source", type=Path, required=True)
            action.add_argument("--original-protocol", type=Path, default=ORIGINAL_PROTOCOL)
        elif name in ("start", "stop"):
            action.add_argument("--replica", choices=REPLICAS, required=True)
            if name == "start":
                action.add_argument("--release", choices=PROFILES, required=True)
    worker = actions.add_parser("serve", help=argparse.SUPPRESS)
    worker.add_argument("--bundle", type=Path, required=True)
    worker.add_argument("--replica", choices=REPLICAS, required=True)
    args = parser.parse_args()
    if args.action == "serve":
        serve(args.bundle, args.replica)
        return
    if args.action == "prepare":
        result = prepare(args.source, args.state, args.original_protocol)
    elif args.action == "start":
        result = start(args.state, args.replica, args.release)
    elif args.action == "stop":
        result = stop(args.state, args.replica)
    else:
        result = {replica: fetch(replica) for replica in REPLICAS}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
