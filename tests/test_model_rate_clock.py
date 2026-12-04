import asyncio
import json

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

from evolve.integrations.harbor._clock_gateway import ClockGateway
from evolve.integrations.harbor._clock_trial import supervise
from evolve.integrations.harbor._model_clock import RATES, ClockExpired, ClockMeteringError, ModelClock

MODEL = "gpt-6.1-terra"
BODY = {"model": MODEL, "reasoning": {"effort": "high"}}
AUTH = {"Authorization": "Bearer trial-local"}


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
    assert RATES == {
        ("deepseek-flash", "high"): 200,
        ("gpt-6-luna", "high"): 120,
        (MODEL, "high"): 40,
        ("gpt-6.2-sol", "xhigh"): 50,
    }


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
