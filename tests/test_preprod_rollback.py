import asyncio
import json
from types import SimpleNamespace

from preprod import campaign


def test_rolling_promotion_and_rollback_prove_parity_before_routing(tmp_path, monkeypatch):
    identities = {name: {"release": "v1", "pid": pid} for name, pid in (("a", 1), ("b", 2))}
    replacements = []
    checked = set()

    class Run:
        def __init__(self, _payloads, _raw, _rate, _duration):
            self.ready = identities
            self.drained = set()
            self.rows = []
            self.time = 0

        def elapsed(self):
            self.time += 0.1
            return self.time

        def event(self, _name, **_details):
            pass

        async def drain(self, replica):
            assert not self.drained
            self.drained.add(replica)

        def restore_route(self, replica):
            key = replica, identities[replica]["release"]
            assert key in checked
            replacements.append(key)
            self.drained.remove(replica)
            self.rows.append({"replica": replica, "release": key[1]})

        async def run(self, controller):
            await controller(self)
            assert not self.drained
            return {"success_pct": 100}

    async def require_releases(expected):
        assert {key: value["release"] for key, value in identities.items()} == expected
        return identities

    async def deploy(run, _args, command, replica, release=None):
        assert replica in run.drained
        assert len(identities) == (2 if command == "stop" else 1)
        if command == "stop":
            del identities[replica]
        else:
            identities[replica] = {"release": release, "pid": len(replacements) + 10}

    def parity(_state, _output, replica, release):
        assert identities[replica]["release"] == release
        checked.add((replica, release))
        return {"pid": identities[replica]["pid"], "fixture_sha256": "fixture",
                "release_sha256": release, "bundle_sha256": "bundle",
                "max_absolute_score_error": 0.0, "exact_rank_parity": True}

    async def no_wait(*_args):
        pass

    monkeypatch.setattr(campaign, "LoadRun", Run)
    monkeypatch.setattr(campaign, "require_releases", require_releases)
    monkeypatch.setattr(campaign, "warm", no_wait)
    monkeypatch.setattr(campaign, "deploy", deploy)
    monkeypatch.setattr(campaign, "verify_parity", parity)
    monkeypatch.setattr(campaign, "window", lambda *_args: {})
    monkeypatch.setattr(campaign, "assess", lambda *_args: {})
    args = SimpleNamespace(state=tmp_path, output=tmp_path, raw=tmp_path)
    protocol = {"resilience": {"rate": 2, "rollout_start_s": 0, "rollout_step_hold_s": 0,
                               "full_v2_hold_s": 0, "rollout_run_s": 10},
                "objectives": {"rollout_success_pct_min": 99}}
    asyncio.run(campaign.rollout(args, [], protocol))
    result = json.loads((tmp_path / "rollout.json").read_text())

    assert replacements == [("b", "v2"), ("a", "v2"), ("a", "v1"), ("b", "v1")]
    assert result["assessment"] == {"rollout_availability": True, "v2_served_both_replicas": True,
                                    "rank_and_score_parity": True}
