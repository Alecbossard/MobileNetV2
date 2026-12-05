"""Run the fixed-rate preproduction pilot, soak, capacity and resilience experiments."""

import argparse
import asyncio
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import httpx
import psutil

from preprod.deploy import owned_pid, record_matches
from preprod.load import (ENDPOINTS, IN_FLIGHT_LIMIT, MIX, PAYLOAD_COUNT, SEED, TOTAL_TIMEOUT,
                          LoadRun, build_payloads, distribution, timer_sleep, wait_until, window_summary,
                          workload_fingerprint)
from preprod.parity import check as verify_parity


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def require_releases(expected):
    async with httpx.AsyncClient(trust_env=False, timeout=4) as client:
        responses = await asyncio.gather(*(client.get(ENDPOINTS[replica] + "/ready") for replica in expected))
    identities = {}
    for replica, response in zip(expected, responses, strict=True):
        response.raise_for_status()
        identity = response.json()
        if (identity.get("replica"), identity.get("release")) != (replica, expected[replica]):
            raise RuntimeError(f"Expected {replica}/{expected[replica]} but observed {identity}.")
        identities[replica] = identity
    return identities


async def warm(payloads, route):
    async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
        for index in range(4):
            responses = await asyncio.gather(*(client.post(ENDPOINTS[replica] + "/score", content=payloads[index].body,
                                                           headers={"Content-Type": "application/json"})
                                               for replica in route))
            for response in responses:
                response.raise_for_status()


async def calibrate(output):
    await timer_sleep(0.002)
    result = {"scope": "request-free absolute monotonic deadlines, 144 arrivals per method and rate",
              "system": platform.platform(), "python": platform.python_version(), "samples": []}
    for timer, sleep in (("event_loop", asyncio.sleep), ("thread_waitable_timer", timer_sleep)):
        for rate in (12, 24):
            start = time.perf_counter()
            lag = []
            for index in range(1, 145):
                scheduled = start + index / rate
                await wait_until(scheduled, sleep)
                lag.append((time.perf_counter() - scheduled) * 1000)
            result["samples"].append({"timer": timer, "rate_req_s": rate, "lag_ms": distribution(lag)})
    write_json(output / "scheduler_calibration.json", result)


async def pilot(args, payloads):
    identities = await require_releases({"a": "v1", "b": "v1"})
    result = {"workload_sha256": workload_fingerprint(payloads), "ready": identities, "stages": []}
    await warm(payloads, ("a", "b"))
    for rate in (2, 6, 12, 24):
        print(f"Pilot {rate} requests/s", flush=True)
        run = LoadRun(payloads, args.raw / f"pilot-{rate}", rate, 8)
        result["stages"].append(await run.run())
        write_json(args.output / "pilot.json", result)
        await asyncio.sleep(2)


def freeze(args, payloads):
    pilot_path = args.output / "pilot.json"
    pilot_result = read_json(pilot_path)
    digest = workload_fingerprint(payloads)
    if pilot_result["workload_sha256"] != digest or len(pilot_result["stages"]) != 4:
        raise ValueError("Complete the pilot on the same workload before freezing the campaign.")
    soak_rate = args.soak_rate
    rates = args.capacity_rates
    if rates != sorted(set(rates)) or not rates[0] > 0:
        raise ValueError("Capacity levels must be unique, increasing and positive.")
    if not 0 < soak_rate <= max(rates) or not 0 < args.resilience_rate <= max(rates):
        raise ValueError("Soak and resilience rates must be positive and within the measured capacity range.")
    path = args.output / "protocol.json"
    if path.exists():
        raise FileExistsError(f"Campaign protocol already frozen at {path}.")
    protocol = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "pilot_sha256": file_hash(pilot_path),
        "workload": {"sha256": digest, "seed": SEED, "test_manifest_sha256": file_hash(args.abo / "manifest.jsonl"),
                     "requests_in_cycle": PAYLOAD_COUNT, "batch_cycle": MIX, "modalities": "all available",
                     "timing": "fixed arrivals; planned arrival through HTTP body parsing; no client queue feedback",
                     "active_timeout_s": TOTAL_TIMEOUT, "max_generator_inflight": IN_FLIGHT_LIMIT},
        "objectives": {"success_pct_min": 99.5, "p95_ms_max": 600, "p99_ms_max": 1200,
                       "generator_p99_lag_ms_max": 25, "generator_sheds_max": 0,
                       "soak_worker_rss_growth_mib_max": 100, "soak_dispatch_span_s_min": 1800,
                       "chaos_recovery_s_max": 45, "rollout_success_pct_min": 99.0},
        "soak": {"rate": soak_rate, "duration_s": 1802},
        "capacity": {"rates": args.capacity_rates, "duration_s_per_stage": 30,
                     "routes": {"one": ["a"], "two": ["a", "b"]},
                     "decision": "highest measured level meeting every latency, availability and generator bound"},
        "resilience": {"rate": args.resilience_rate, "fault_s": 15, "offline_hold_s": 20,
                       "fault_run_s": 105, "rollout_start_s": 15, "rollout_step_hold_s": 12,
                       "full_v2_hold_s": 18, "rollout_run_s": 195},
        "selection_rationale": args.rationale,
        "environment": {"system": platform.platform(), "python": platform.python_version(),
                        "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
                        "ram_mib": round(psutil.virtual_memory().total / 1024**2)},
    }
    write_json(path, protocol)
    print(f"Frozen campaign protocol: {path}", flush=True)


def assess(result, objectives):
    lag = result["scheduler_lag_ms"]["p99"]
    p95 = result["latency_ms"]["p95"]
    p99 = result["latency_ms"]["p99"]
    return {
        "success": result["success_pct"] >= objectives["success_pct_min"],
        "p95_latency": p95 is not None and p95 <= objectives["p95_ms_max"],
        "p99_latency": p99 is not None and p99 <= objectives["p99_ms_max"],
        "generator_lag": lag is not None and lag <= objectives["generator_p99_lag_ms_max"],
        "generator_sheds": result["outcomes"].get("generator_shed", 0) <= objectives["generator_sheds_max"],
    }


async def soak(args, payloads, protocol):
    ready = await require_releases({"a": "v1", "b": "v1"})
    await warm(payloads, ("a", "b"))
    params = protocol["soak"]
    run = LoadRun(payloads, args.raw / "soak", params["rate"], params["duration_s"])
    print(f"Starting {params['duration_s']} s soak at {params['rate']} req/s", flush=True)
    result = await run.run()
    result["starting_replicas"] = ready
    objectives = protocol["objectives"]
    assessment = assess(result, objectives)
    assessment["dispatch_span"] = result["dispatch_span_s"] >= objectives["soak_dispatch_span_s_min"]
    processes = result["resources"]["processes"]
    assessment["memory"] = all(worker["rss_mib_late_minus_early"] <= objectives["soak_worker_rss_growth_mib_max"]
                               for name, worker in processes.items() if name != "generator")
    assessment["both_replicas_serving"] = set(result["replica_successes"]) == set(ready)
    result["assessment"] = assessment
    write_json(args.output / "soak.json", result)


async def capacity(args, payloads, protocol):
    ready = await require_releases({"a": "v1", "b": "v1"})
    config = protocol["capacity"]
    result = {"starting_replicas": ready, "stages": {}, "best_measured_passing_req_s": {},
              "deployment_events": []}

    async def control(action, replica, release=None):
        started = datetime.now(timezone.utc)
        command = deploy_command(args, action, replica, release)
        returncode, output = await subprocess_output(command)
        result["deployment_events"].append({"started_utc": started.isoformat(), "action": action,
                                            "replica": replica, "release": release, "exit_code": returncode,
                                            "output": output})
        if returncode:
            raise RuntimeError(f"Deployment command failed ({returncode}): {' '.join(command)}\n{output}")

    await control("stop", "b")
    try:
        for name, route in config["routes"].items():
            if name == "two":
                await control("start", "b", "v1")
            stages = result["stages"][name] = []
            for rate in config["rates"]:
                await require_releases(dict.fromkeys(route, "v1"))
                await warm(payloads, route)
                print(f"Capacity {name} replica(s), {rate} req/s", flush=True)
                run = LoadRun(payloads, args.raw / f"capacity-{name}-{rate:g}", rate,
                              config["duration_s_per_stage"], route=tuple(route))
                stage = await run.run()
                stage["assessment"] = assess(stage, protocol["objectives"])
                stages.append(stage)
                passing = [item["target_req_s"] for item in stages if all(item["assessment"].values())]
                result["best_measured_passing_req_s"][name] = max(passing, default=None)
                if await quiescent(route):
                    stage["cooldown"] = "completed score counters quiet for at least 1.5 s"
                else:
                    for replica in route:
                        await control("stop", replica)
                        await control("start", replica, "v1")
                    stage["cooldown"] = "restarted workers to clear lingering timed-out requests"
                write_json(args.output / "capacity.json", result)
    finally:
        await control("start", "b", "v1")
    result["ending_replicas"] = await require_releases({"a": "v1", "b": "v1"})
    write_json(args.output / "capacity.json", result)


async def quiescent(route):
    """Keep client timeouts from leaking residual work into the next stage."""
    async with httpx.AsyncClient(trust_env=False, timeout=1) as client:
        consecutive = 0
        previous = None
        for _ in range(24):
            counters = None
            try:
                responses = await asyncio.gather(*(client.get(ENDPOINTS[replica] + "/metrics") for replica in route))
                counters = tuple(response.json()["requests"] for response in responses if response.is_success)
            except (httpx.HTTPError, KeyError, ValueError):
                pass
            if counters is not None and len(counters) == len(route) and counters == previous:
                consecutive += 1
                if consecutive >= 3:
                    return True
            else:
                consecutive = 0
            previous = counters
            await asyncio.sleep(0.5)
    return False


def deploy_command(args, action, replica, release):
    command = [sys.executable, "-m", "preprod.deploy", action, "--replica", replica, "--state", str(args.state)]
    if release:
        command.extend(("--release", release))
    return command


async def subprocess_output(command):
    process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.STDOUT)
    output, _ = await process.communicate()
    return process.returncode, output.decode("utf-8", errors="replace").strip()


async def deploy(run, args, action, replica, release=None):
    command = deploy_command(args, action, replica, release)
    run.event("deploy_started", action=action, replica=replica, release=release)
    status, output = await subprocess_output(command)
    run.event("deploy_finished", action=action, replica=replica, release=release, exit_code=status, output=output)
    if status:
        raise RuntimeError(f"Deployment command failed ({status}): {' '.join(command)}\n{output}")


async def wait_ready(run, replica, release, deadline=45):
    end = run.elapsed() + deadline
    while run.elapsed() < end:
        identity = run.ready.get(replica)
        if identity and identity["release"] == release:
            return identity
        await asyncio.sleep(0.1)
    raise TimeoutError(f"Replica {replica} did not advertise release {release} within {deadline} s.")


def window(start, end, rows):
    return {"start_s": start, "end_s": end,
            **window_summary([row for row in rows if start <= row["scheduled_s"] < end], end - start)}


async def fault(args, payloads, protocol):
    initial = await require_releases({"a": "v1", "b": "v1"})
    await warm(payloads, ("a", "b"))
    config = protocol["resilience"]
    milestones = {}

    async def injure(run):
        await asyncio.sleep(config["fault_s"])
        victim = initial["a"]["pid"]
        current = (await require_releases({"a": "v1", "b": "v1"}))["a"]
        record_path = args.state / "replica-a.json"
        if (current != initial["a"] or not record_matches(record_path, current)
                or not owned_pid(read_json(record_path)["launcher_pid"], victim)):
            raise RuntimeError("Refused to kill a replica whose identity or ownership changed before injection.")
        psutil.Process(victim).kill()
        milestones["kill_s"] = run.elapsed()
        run.event("fault_kill", replica="a", pid=victim)
        await asyncio.sleep(config["offline_hold_s"])
        milestones["restart_s"] = run.elapsed()
        await deploy(run, args, "start", "a", "v1")
        identity = await wait_ready(run, "a", "v1")
        if identity["pid"] == victim:
            raise RuntimeError("The restored endpoint did not replace the killed process.")
        milestones["restored_s"] = run.elapsed()
        milestones["restored_replica"] = identity
        run.event("fault_restored", replica="a", pid=identity["pid"])

    run = LoadRun(payloads, args.raw / "fault", config["rate"], config["fault_run_s"])
    result = await run.run(injure)
    result["milestones"] = milestones
    result["windows_by_event"] = {
        "before": window(0, milestones["kill_s"], run.rows),
        "offline": window(milestones["kill_s"], milestones["restart_s"], run.rows),
        "restart": window(milestones["restart_s"], milestones["restored_s"], run.rows),
        "restored": window(milestones["restored_s"], config["fault_run_s"], run.rows),
    }
    kill = milestones["kill_s"]
    routed_success = min((row["end_s"] for row in run.rows if row["outcome"] == "ok"
                          and row["replica"] == "b" and row["scheduled_s"] >= kill), default=None)
    result["recovery_s"] = round(milestones["restored_s"] - kill, 3)
    result["time_to_first_success_on_survivor_s"] = round(routed_success - kill, 3) if routed_success else None
    result["restart_to_ready_s"] = round(milestones["restored_s"] - milestones["restart_s"], 3)
    result["assessment"] = assess(result, protocol["objectives"])
    result["assessment"]["recovery"] = result["recovery_s"] <= protocol["objectives"]["chaos_recovery_s_max"]
    write_json(args.output / "fault.json", result)


async def rollout(args, payloads, protocol):
    await require_releases({"a": "v1", "b": "v1"})
    await warm(payloads, ("a", "b"))
    config = protocol["resilience"]
    milestones = {}
    parity_checks = {}

    async def parity(run, replica, release):
        run.event("parity_started", replica=replica, release=release,
                  outside_fixed_rate_workload=True)
        result = await asyncio.to_thread(verify_parity, args.state, args.output / "parity", replica, release)
        parity_checks[f"{replica}/{release}"] = {
            key: result[key] for key in ("pid", "fixture_sha256", "release_sha256", "bundle_sha256",
                                         "max_absolute_score_error", "exact_rank_parity")
        }
        run.event("parity_verified", replica=replica, release=release, **parity_checks[f"{replica}/{release}"])

    async def replace(run, replica, release):
        before = run.ready.get("a" if replica == "b" else "b")
        if before is None:
            raise RuntimeError("The other replica must be ready before a rolling replacement.")
        await run.drain(replica)
        await deploy(run, args, "stop", replica)
        await deploy(run, args, "start", replica, release)
        identity = await wait_ready(run, replica, release)
        milestones[f"{replica}_{release}_ready_s"] = run.elapsed()
        run.event("replacement_ready", replica=replica, release=release, pid=identity["pid"])
        await parity(run, replica, release)
        run.restore_route(replica)
        milestones[f"{replica}_{release}_serving_s"] = run.elapsed()

    async def promote_and_rollback(run):
        await asyncio.sleep(config["rollout_start_s"])
        milestones["rollout_s"] = run.elapsed()
        await replace(run, "b", "v2")
        await asyncio.sleep(config["rollout_step_hold_s"])
        await replace(run, "a", "v2")
        await asyncio.sleep(config["full_v2_hold_s"])
        milestones["rollback_s"] = run.elapsed()
        await replace(run, "a", "v1")
        await asyncio.sleep(config["rollout_step_hold_s"])
        await replace(run, "b", "v1")
        milestones["final_identities"] = await require_releases({"a": "v1", "b": "v1"})

    run = LoadRun(payloads, args.raw / "rollout", config["rate"], config["rollout_run_s"])
    result = await run.run(promote_and_rollback)
    result["milestones"] = milestones
    result["parity_checks"] = parity_checks
    result["rollback_to_both_v1_ready_s"] = round(milestones["b_v1_ready_s"] - milestones["rollback_s"], 3)
    result["rollout_to_both_v2_ready_s"] = round(milestones["a_v2_ready_s"] - milestones["rollout_s"], 3)
    result["rollback_to_both_v1_serving_s"] = round(milestones["b_v1_serving_s"] - milestones["rollback_s"], 3)
    result["rollout_to_both_v2_serving_s"] = round(milestones["a_v2_serving_s"] - milestones["rollout_s"], 3)
    result["windows_by_event"] = {
        "before": window(0, milestones["rollout_s"], run.rows),
        "upgrade": window(milestones["rollout_s"], milestones["a_v2_serving_s"], run.rows),
        "all_v2": window(milestones["a_v2_serving_s"], milestones["rollback_s"], run.rows),
        "rollback": window(milestones["rollback_s"], milestones["b_v1_serving_s"], run.rows),
        "all_v1_again": window(milestones["b_v1_serving_s"], config["rollout_run_s"], run.rows),
    }
    result["assessment"] = assess(result, protocol["objectives"])
    result["assessment"]["rollout_availability"] = result["success_pct"] >= protocol["objectives"]["rollout_success_pct_min"]
    result["assessment"]["v2_served_both_replicas"] = all(
        any(row.get("replica") == replica and row.get("release") == "v2" for row in run.rows)
        for replica in ("a", "b"))
    result["assessment"]["rank_and_score_parity"] = len(parity_checks) == 4 and all(
        result["exact_rank_parity"] for result in parity_checks.values())
    write_json(args.output / "rollout.json", result)


def finalize(args, protocol_path, protocol):
    inventory = {"protocol_sha256": file_hash(protocol_path), "summaries": {}, "raw_logs": {}, "cross_checks": {}}
    stages = {}
    for name in ("soak", "capacity", "fault", "rollout"):
        filename = args.output / f"{name}.json"
        stages[name] = read_json(filename)
        inventory["summaries"][filename.name] = file_hash(filename)
    for filename in sorted(args.output.glob("parity/*.json")):
        inventory["summaries"][filename.relative_to(args.output).as_posix()] = file_hash(filename)

    measured = {name: stages[name] for name in ("soak", "fault", "rollout")}
    fixed_runs = {"soak": protocol["soak"], **{
        name: {"rate": protocol["resilience"]["rate"], "duration_s": protocol["resilience"][f"{name}_run_s"]}
        for name in ("fault", "rollout")
    }}
    for name, config in fixed_runs.items():
        if (measured[name]["target_req_s"], measured[name]["duration_s"]) != (config["rate"], config["duration_s"]):
            raise RuntimeError(f"Measured rate or duration differs from the frozen {name} protocol.")
    capacity = stages["capacity"]["stages"]
    for name, levels in capacity.items():
        if ([result["target_req_s"] for result in levels] != protocol["capacity"]["rates"]
                or any(result["duration_s"] != protocol["capacity"]["duration_s_per_stage"] for result in levels)):
            raise RuntimeError(f"Capacity rates or durations do not match the frozen protocol for {name}.")
        measured.update({f"capacity-{name}-{result['target_req_s']:g}": result for result in levels})
    if set(capacity) != set(protocol["capacity"]["routes"]):
        raise RuntimeError("Both capacity route configurations must be measured.")
    pilot = read_json(args.output / "pilot.json")["stages"]
    measured.update({f"pilot-{stage['target_req_s']:g}": stage for stage in pilot})

    for name, summary in measured.items():
        paths = {kind: args.raw / name / f"{kind}.jsonl.gz" for kind in ("requests", "resources", "events")}
        for path in paths.values():
            inventory["raw_logs"][path.relative_to(args.raw).as_posix()] = {
                "sha256": file_hash(path), "bytes": path.stat().st_size}
        with gzip.open(paths["requests"], "rt", encoding="utf-8") as source:
            rows = [json.loads(line) for line in source]
        expected = math.floor(summary["target_req_s"] * summary["duration_s"]) + 1
        if sorted(row["index"] for row in rows) != list(range(expected)):
            raise RuntimeError(f"Incomplete or repeated arrival indices in {name}.")
        computed = window_summary(rows, summary["duration_s"])
        for key in ("requests", "successes", "outcomes", "replica_successes", "release_successes", "dispatch_span_s"):
            if computed[key] != summary[key]:
                raise RuntimeError(f"Raw log does not match {name} summary field {key}.")
        with gzip.open(paths["resources"], "rt", encoding="utf-8") as source:
            resources = [json.loads(line) for line in source]
        with gzip.open(paths["events"], "rt", encoding="utf-8") as source:
            events = [json.loads(line) for line in source]
        if len(resources) != summary["resources"]["samples"] or events != summary["timeline"]:
            raise RuntimeError(f"Resource or event logs do not match {name} summary.")
        inventory["cross_checks"][name] = {"arrival_rows": expected, "replica_successes": computed["replica_successes"],
                                            "dispatch_span_s": computed["dispatch_span_s"], "resource_rows": len(resources),
                                            "event_rows": len(events), "matches_summary": True}
    write_json(args.output / "inventory.json", inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "pilot", "freeze", "soak", "capacity", "fault", "rollout", "finalize"))
    parser.add_argument("--abo", type=Path, default=Path("data/catalog"))
    parser.add_argument("--raw", type=Path, default=Path("data/preprod/charge"))
    parser.add_argument("--output", type=Path, default=Path("results/preprod/charge"))
    parser.add_argument("--state", type=Path, default=Path("data/preprod/deployment"))
    parser.add_argument("--soak-rate", type=float, default=3)
    parser.add_argument("--capacity-rates", type=float, nargs="+", default=[2, 3, 4, 6, 8, 12])
    parser.add_argument("--resilience-rate", type=float, default=2)
    parser.add_argument("--rationale", default="Load selected after pilot to reserve headroom for both replicas.")
    args = parser.parse_args()
    if args.stage == "calibrate":
        asyncio.run(calibrate(args.output))
        return
    payloads = build_payloads(args.abo)
    if args.stage == "pilot":
        asyncio.run(pilot(args, payloads))
    elif args.stage == "freeze":
        freeze(args, payloads)
    else:
        protocol_path = args.output / "protocol.json"
        protocol = read_json(protocol_path)
        if file_hash(args.output / "pilot.json") != protocol["pilot_sha256"]:
            raise ValueError("The pilot evidence differs from the frozen protocol.")
        if file_hash(args.abo / "manifest.jsonl") != protocol["workload"]["test_manifest_sha256"]:
            raise ValueError("The ABO manifest differs from the frozen protocol.")
        if workload_fingerprint(payloads) != protocol["workload"]["sha256"]:
            raise ValueError("The load workload differs from the frozen protocol.")
        stages = {"soak": soak, "capacity": capacity, "fault": fault, "rollout": rollout}
        if args.stage in stages:
            asyncio.run(stages[args.stage](args, payloads, protocol))
        else:
            finalize(args, protocol_path, protocol)


if __name__ == "__main__":
    main()
