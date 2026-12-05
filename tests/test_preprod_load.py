import asyncio

import httpx

from preprod.campaign import assess
from preprod.load import MIX, LoadRun, Payload, distribution, window_summary


def test_workload_mix_balances_both_round_robin_replicas():
    assert sorted(MIX[::2]) == sorted(MIX[1::2]) == [1, 8]


def test_ready_peer_is_preferred_and_drained_worker_is_excluded(tmp_path):
    run = LoadRun([], tmp_path, 1, 1)
    run.ready = {"a": None, "b": {"release": "v1"}}
    assert run._targets(0) == ["b", "a"]
    run.drained.add("a")
    assert run._targets(0) == ["b"]


def test_transport_retry_preserves_original_arrival_and_release_attribution(tmp_path):
    async def verify():
        attempts = []

        def fake_server(request):
            attempts.append(request.url.port)
            if request.url.port == 8101:
                raise httpx.ConnectError("test unavailable", request=request)
            return httpx.Response(200, headers={"X-Catalog-Release": "v2", "X-Catalog-Replica": "b"},
                                  json={"ranked": [{"id": "one", "rank": 1, "score": 0.7}]})

        run = LoadRun([Payload(b"{}", frozenset({"one"}))], tmp_path, 1, 1)
        run.elapsed = lambda: 0.029
        run._record = run.rows.append
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake_server)) as client:
            await run._request(client, 0, 0)
        assert attempts == [8101, 8102]
        assert run.rows[0]["attempts"][0]["outcome"] == "transport"
        summary = window_summary(run.rows, 1)
        assert summary["retried_requests"] == 1
        assert summary["release_successes"] == {"v2": 1}
        assert summary["latency_ms"] == {"p50": 29.0, "p95": 29.0, "p99": 29.0}

    asyncio.run(verify())


def test_assessment_rejects_all_failed_stage_and_interpolates_percentiles():
    assert distribution([1, 3]) == {"p50": 2.0, "p95": 2.9, "p99": 2.98}
    result = {"success_pct": 0, "latency_ms": {"p95": None, "p99": None},
              "scheduler_lag_ms": {"p99": 8}, "outcomes": {"timeout": 4}}
    objectives = {"success_pct_min": 99.5, "p95_ms_max": 600, "p99_ms_max": 1200,
                  "generator_p99_lag_ms_max": 25, "generator_sheds_max": 0}
    assert assess(result, objectives) == {"success": False, "p95_latency": False, "p99_latency": False,
                                          "generator_lag": True, "generator_sheds": True}
