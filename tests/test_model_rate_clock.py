import asyncio
import json
import os
import subprocess
import sys
import tempfile
import tomllib

import pytest
from aiohttp import ClientConnectionError, ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

from evolve.integrations.harbor._clock_gateway import CODEX_STREAM_IDLE_TIMEOUT_MS, ClockGateway
from evolve.integrations.harbor._clock_trial import supervise
from evolve.integrations.harbor._model_clock import (
    MODEL_PROFILES,
    RATE_SNAPSHOT_ENV,
    ClockExpired,
    ClockMeteringError,
    ModelClock,
    ModelProfile,
    parse_model_profiles,
)
from evolve.integrations.harbor._model_selection import ModelSelection
from evolve.integrations.harbor.codex_benchmark import CodexTarget
from scripts.examples.codex_baseline import run as campaign

MODEL = "gpt-6.1-terra"
BODY = {"model": MODEL, "reasoning": {"effort": "high"}}
AUTH = {"Authorization": "Bearer trial-local"}


@pytest.fixture(autouse=True)
def example_clock_profile(monkeypatch):
    # These synthetic timings use a 40 tok/s fixture even if an experimenter edits the config.
    monkeypatch.setitem(MODEL_PROFILES, MODEL, ModelProfile("high", 40, 128_000, 1_000_000))


def test_clocked_codex_waits_for_gateway_and_leaves_retries_to_the_gateway(tmp_path):
    agent = CodexTarget(
        logs_dir=tmp_path,
        version="0.173.0",
        extra_env={
            "OPENAI_BASE_URL": "http://127.0.0.1:18457/v1",
            "OPENAI_API_KEY": "test-key",
            "RSIHUB_AGENT_CLOCK": "model-rate-v1",
        },
    )

    flags = agent.build_cli_flags()

    assert f"model_providers.evolve_http.stream_idle_timeout_ms={CODEX_STREAM_IDLE_TIMEOUT_MS}" in flags
    assert "model_providers.evolve_http.request_max_retries=0" in flags
    assert "model_providers.evolve_http.stream_max_retries=0" in flags


def test_worker_charges_the_launchers_rate_snapshot():
    text = (
        '[profiles."my.model"]\nreasoning_effort="high"\ntokens_per_second=12.5\n'
        'max_output_tokens=100\ncontext_window=1000\n[models.mock."my.model"]\n'
    )
    env = {**os.environ, RATE_SNAPSHOT_ENV: text}
    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from evolve.integrations.harbor._model_clock import ModelClock; "
            "c=ModelClock(10, 'my.model', 'high', lambda: 0); "
            "cap=c.begin({'model':'my.model','reasoning':{'effort':'high'}}, c.profile.max_output_tokens); "
            "c.settle({'output_tokens':25},cap); print(cap, c.remaining)",
        ],
        env=env,
        text=True,
    )
    assert result.strip() == "100 8.0"


@pytest.mark.parametrize("bad_rate", ["0", "-2", "nan", "inf", "true", '"40"'])
def test_invalid_rates_rejected_while_loading(bad_rate):
    with pytest.raises(ValueError, match="tokens_per_second"):
        parse_model_profiles(
            tomllib.loads(
                f'[profiles.m]\nreasoning_effort="high"\ntokens_per_second={bad_rate}\n'
                "max_output_tokens=100\ncontext_window=1000"
            )
        )


def test_changed_rate_cannot_relabel_an_existing_run(tmp_path, monkeypatch):
    manifest = {
        "agent_clock": campaign.MODE,
        "model": MODEL,
        "reasoning_effort": "high",
        "tokens_per_second": 20,
        "model_max_output_tokens": 128_000,
        "model_context_window": 1_000_000,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="new run directory"):
        selection = ModelSelection(None, MODEL, MODEL, MODEL, "https://model.example/v1", "fake-key")
        campaign.write_configs(tmp_path, tmp_path, selection, {"network": {"proxy_url": ""}}, MODEL_PROFILES)
    assert json.loads(path.read_text()) == manifest


@pytest.mark.parametrize("server_rate", [10, 80])
def test_same_step_deadline_for_slow_and_fast_terra(server_rate):
    now = [0.0]
    clock = ModelClock(107, MODEL, "high", lambda: now[0])
    now[0] += 5
    cap = clock.begin(BODY, 10000)
    assert cap == 4080
    now[0] += 4000 / server_rate
    clock.settle({"output_tokens": 4000, "output_tokens_details": {"reasoning_tokens": 1000}}, cap)
    assert clock.remaining == 2
    now[0] += 2
    with pytest.raises(ClockExpired):
        clock.check()
    assert clock.snapshot()["model_reference_s"] == 100
    assert clock.snapshot()["wall_elapsed_s"] == 7 + 4000 / server_rate


def test_parallel_tools_charge_the_union_even_during_a_model_request():
    now = [0.0]
    clock = ModelClock(100, MODEL, "high", lambda: now[0])
    cap = clock.begin({**BODY, "max_output_tokens": 1000}, 2000)
    now[0] = 3
    clock.tool("compile", True)
    now[0] = 4
    clock.tool("test", True)
    now[0] = 7
    clock.tool("compile", False)
    now[0] = 9
    clock.tool("test", False)
    now[0] = 20
    clock.settle({"output_tokens": 800}, cap)
    assert (clock.remaining, clock.non_model, clock.pure_wait) == (74, 6, 14)


def test_gateway_holds_tool_until_usage_and_isolates_eight_trials(tmp_path):
    async def test():
        terminal = asyncio.Event()
        connected = asyncio.Event()
        caps = []

        async def upstream(req):
            body = await req.json()
            caps.append(body["max_output_tokens"])
            pipe = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await pipe.prepare(req)
            await pipe.write(b'data: {"type":"response.output_item.done","item":{"type":"function_call"}}\n\n')
            connected.set()
            await terminal.wait()
            pkt = {
                "type": "response.completed",
                "response": {"id": "r1", "status": "completed", "usage": {"output_tokens": 400}},
            }
            await pipe.write(b"data: " + json.dumps(pkt).encode() + b"\n\n")
            return pipe

        app = web.Application()
        app.router.add_post("/responses", upstream)
        async with TestServer(app) as provider, ClientSession() as client:

            async def one(idx):
                g = ClockGateway(
                    client,
                    str(provider.make_url("")),
                    "mock",
                    None,
                    tmp_path / f"{idx}.jsonl",
                    tmp_path / "suite.jsonl",
                )
                g.clock = ModelClock(20 + idx, MODEL, "high", lambda: 0.0)
                async with TestClient(TestServer(g.app())) as cli:
                    res = await cli.post("/v1/responses", json={**BODY, "stream": True}, headers=AUTH)
                    await connected.wait()
                    assert not res.content.total_bytes
                    return await res.text(), g.clock.snapshot()

            tasks = [asyncio.create_task(one(i)) for i in range(8)]
            try:
                async with asyncio.timeout(5):
                    while len(caps) < 8:
                        await asyncio.sleep(0.001)
                    # All clients have headers. No executable events have been delivered.
                    await asyncio.sleep(0.02)
                    terminal.set()
                    results = await asyncio.gather(*tasks)
            finally:
                terminal.set()
                await asyncio.gather(*tasks, return_exceptions=True)
            assert sorted(caps) == [(20 + i) * 40 for i in range(8)]
            rows = [json.loads(line) for line in (tmp_path / "suite.jsonl").read_text().splitlines()]
            by_request = {event["seq"]: [] for event in rows}
            for event in rows:
                by_request[event["seq"]].append(event["event"])
                if event["event"] == "end":
                    assert event["usage"]["output_tokens"] == 400 and event["status"] == 200
            assert len(by_request) == 8
            assert all(events == ["start", "transport", "end"] for events in by_request.values())
            for i, (wire, receipt) in enumerate(results):
                assert "function_call" in wire
                assert receipt["remaining_s"] == 10 + i

    asyncio.run(test())


@pytest.mark.parametrize(
    ("usage", "exc"),
    [({}, ClockMeteringError), ({"output_tokens": 401}, ClockMeteringError), ({"output_tokens": 400}, ClockExpired)],
)
def test_uncertified_or_exhausting_response_never_releases_action(tmp_path, usage, exc):
    async def test():
        async def upstream(request):
            return web.json_response({"status": "completed", "usage": usage, "output": [{"type": "function_call"}]})

        app = web.Application()
        app.router.add_post("/responses", upstream)
        async with TestServer(app) as server, ClientSession() as client:
            gate = ClockGateway(client, str(server.make_url("")), "mock", None, tmp_path / "log")
            gate.clock = ModelClock(10, MODEL, "high", lambda: 0.0)
            async with TestClient(TestServer(gate.app())) as cli:
                res = await cli.post("/v1/responses", json=BODY, headers=AUTH)
                assert res.status == 409
                assert "function_call" not in await res.text()
                assert isinstance(gate.clock.error, exc)

    asyncio.run(test())


def test_gateway_retries_ten_transport_attempts_with_one_idempotency_key(tmp_path, monkeypatch):
    async def test():
        attempted_routes = []
        idempotency_keys = []
        delays = []

        class FailingClient:
            async def post(self, *args, proxy=None, headers=None, **kwargs):
                attempted_routes.append(proxy)
                idempotency_keys.append(headers["Idempotency-Key"])
                raise ClientConnectionError("upstream unavailable")

        async def skip_delay(seconds):
            delays.append(seconds)

        monkeypatch.setattr("evolve.integrations.harbor._clock_gateway.asyncio.sleep", skip_delay)
        gateway = ClockGateway(
            FailingClient(),
            "https://model.example/v1",
            "mock",
            "http://proxy.example",
            tmp_path / "requests.jsonl",
            max_transport_attempts=10,
        )

        with tempfile.SpooledTemporaryFile() as spool:
            with pytest.raises(ClockMeteringError, match="after 10 attempt"):
                await gateway.receive(BODY, spool, 1)

        assert attempted_routes == [None, "http://proxy.example"] * 5
        assert len(set(idempotency_keys)) == 1
        events = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
        attempts = [event for event in events if event["event"] == "transport"]
        assert [event["attempt"] for event in attempts] == list(range(1, 11))
        assert len([event for event in events if event["event"] == "attempt_failed"]) == 10
        assert len(delays) == 9

    asyncio.run(test())


def test_gateway_retries_a_stalled_stream_without_releasing_partial_events(tmp_path, monkeypatch):
    async def test():
        request_keys = []
        request_numbers = []
        monkeypatch.setattr("evolve.integrations.harbor._clock_gateway.UPSTREAM_IDLE_TIMEOUT_S", 0.03)

        async def upstream(request):
            request_keys.append(request.headers["Idempotency-Key"])
            request_numbers.append(len(request_numbers) + 1)
            pipe = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await pipe.prepare(request)
            if request_numbers[-1] == 1:
                partial = {
                    "type": "response.output_item.done",
                    "item": {"type": "function_call", "name": "exec_command"},
                }
                await pipe.write(b"data: " + json.dumps(partial).encode() + b"\n\n")
                await asyncio.sleep(0.2)
            else:
                packet = {
                    "id": "response-retry",
                    "status": "completed",
                    "usage": {"output_tokens": 1},
                    "output": [{"type": "message", "role": "assistant", "content": []}],
                }
                terminal = {"type": "response.completed", "response": packet}
                await pipe.write(b"data: " + json.dumps(terminal).encode() + b"\n\n")
                await pipe.write_eof()
            return pipe

        app = web.Application()
        app.router.add_post("/responses", upstream)
        async with TestServer(app) as provider, ClientSession() as client:
            gateway = ClockGateway(
                client,
                str(provider.make_url("")),
                "mock",
                None,
                tmp_path / "request.jsonl",
                max_transport_attempts=2,
            )
            gateway.clock = ModelClock(20, MODEL, "high", lambda: 0.0)
            async with TestClient(TestServer(gateway.app())) as codex:
                response = await codex.post("/v1/responses", json={**BODY, "stream": True}, headers=AUTH)
                output = await response.text()

        events = [json.loads(line) for line in (tmp_path / "request.jsonl").read_text().splitlines()]
        retries = [event for event in events if event["event"] == "attempt_failed"]
        assert response.status == 200
        assert len(request_numbers) == 2
        assert len(set(request_keys)) == 1
        assert len(retries) == 1
        assert retries[0]["phase"] == "response_body"
        assert '"response.completed"' in output
        assert "function_call" not in output
        assert gateway.clock.snapshot()["output_tokens"] == 1

    asyncio.run(test())


@pytest.mark.parametrize("first_status", [401, 429])
def test_gateway_retries_transient_http_status_only(tmp_path, first_status):
    async def test():
        calls = []

        async def upstream(request):
            calls.append(request.headers["Idempotency-Key"])
            if len(calls) == 1:
                return web.Response(status=first_status)
            return web.json_response({"status": "completed", "usage": {"output_tokens": 1}, "output": []})

        app = web.Application()
        app.router.add_post("/responses", upstream)
        async with TestServer(app) as provider, ClientSession() as client:
            gateway = ClockGateway(client, str(provider.make_url("")), "mock", None, tmp_path / "request.jsonl")
            gateway.clock = ModelClock(10, MODEL, "high", lambda: 0.0)
            async with TestClient(TestServer(gateway.app())) as codex:
                response = await codex.post("/v1/responses", json=BODY, headers=AUTH)
                await response.read()

        assert len(calls) == (1 if first_status == 401 else 2)
        assert len(set(calls)) == 1
        assert response.status == (409 if first_status == 401 else 200)

    asyncio.run(test())


def test_gateway_retries_when_response_headers_never_arrive(tmp_path, monkeypatch):
    async def test():
        calls = []
        monkeypatch.setattr("evolve.integrations.harbor._clock_gateway.UPSTREAM_IDLE_TIMEOUT_S", 0.03)

        async def upstream(request):
            calls.append(request.headers["Idempotency-Key"])
            if len(calls) == 1:
                await asyncio.sleep(0.2)
            return web.json_response({"status": "completed", "usage": {"output_tokens": 1}, "output": []})

        app = web.Application()
        app.router.add_post("/responses", upstream)
        async with TestServer(app) as provider, ClientSession() as client:
            gateway = ClockGateway(client, str(provider.make_url("")), "mock", None, tmp_path / "request.jsonl")
            gateway.clock = ModelClock(10, MODEL, "high", lambda: 0.0)
            async with TestClient(TestServer(gateway.app())) as codex:
                response = await codex.post("/v1/responses", json=BODY, headers=AUTH)
                await response.read()

        events = [json.loads(line) for line in (tmp_path / "request.jsonl").read_text().splitlines()]
        assert response.status == 200
        assert len(calls) == 2
        assert calls[0] == calls[1]
        assert next(event for event in events if event["event"] == "attempt_failed")["phase"] == "response_headers"

    asyncio.run(test())


def test_local_tool_timeout_is_enforced_without_another_request(tmp_path):
    async def test():
        clock = ModelClock(0.1, MODEL, "high")
        cancelled = asyncio.Event()

        async def agent():
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        with pytest.raises(ClockExpired):
            await asyncio.wait_for(supervise(agent(), clock, tmp_path), 2)
        assert cancelled.is_set()
        assert json.loads((tmp_path / "agent-clock.json").read_text())["timed_out"]

    asyncio.run(test())
