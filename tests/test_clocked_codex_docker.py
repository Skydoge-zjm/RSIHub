"""Explicit deployment smoke using the installed Codex and a local fake API."""

import asyncio
import json
import os
import sys
import tomllib
import uuid

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from evolve.integrations.harbor._model_clock import RATE_SNAPSHOT_ENV
from scripts.examples.codex_baseline import run as campaign


@pytest.mark.slow
@pytest.mark.parametrize("suite", ["tb21", "deepswe11"])
def test_real_codex_reference_deadline(tmp_path, suite):
    if not campaign.CODEX.is_dir() or not (campaign.TEMPLATE_ASSETS / "net-bridge").exists():
        pytest.skip("requires the xd610 Codex and static bridge installations")

    async def run():
        deep = suite == "deepswe11"
        marker_file = "/app/clock-marker.txt" if deep else "/tmp/clock-tool-ran"
        model = "gpt-6.1-terra"
        api_model = "relay/gpt-6.1-terra"
        calls = {"slow": 0, "exhaust": 0}

        async def respond(request):
            body = await request.json()
            assert body["model"] == api_model
            assert request.headers["Authorization"] == "Bearer synthetic"
            kind = "exhaust" if "CLOCK_EXHAUST_CASE" in json.dumps(body["input"]) else "slow"
            calls[kind] += 1
            sequence = calls[kind]
            rid = "resp_" + uuid.uuid4().hex
            tokens = 40
            if sequence == 1:
                if kind == "slow":
                    await asyncio.sleep(15)
                else:
                    tokens = body["max_output_tokens"]
                item = {
                    "id": "fc_" + rid,
                    "type": "function_call",
                    "status": "completed",
                    "name": "exec_command",
                    "call_id": "call_" + rid,
                    "arguments": json.dumps({"cmd": f"echo clock-smoke > {marker_file}"}),
                }
            else:
                item = {
                    "id": "msg_" + rid,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
                }
            base = {"id": rid, "object": "response", "model": api_model, "created_at": 0}
            events = [
                {"type": "response.created", "response": {**base, "status": "in_progress", "output": []}},
                {"type": "response.output_item.done", "output_index": 0, "item": item},
                {
                    "type": "response.completed",
                    "response": {
                        **base,
                        "status": "completed",
                        "output": [item],
                        "usage": {"input_tokens": 100, "output_tokens": tokens, "total_tokens": 100 + tokens},
                    },
                },
            ]
            return web.Response(
                content_type="text/event-stream", text="".join("data: " + json.dumps(e) + "\n\n" for e in events)
            )

        tasks = []
        image = "alexgshaw/cobol-modernization:20251031"
        if deep:
            spec = campaign.TASK_ROOT / "datasets/deepswe-1.1/abs-module-cache-flags/task.toml"
            image = tomllib.loads(spec.read_text())["environment"]["docker_image"]
        for kind in calls:
            d = tmp_path / f"clock-{kind}"
            (d / "environment").mkdir(parents=True)
            (d / "tests").mkdir()
            (d / "environment" / "Dockerfile").write_text(f"FROM {image}\n")
            collect = (
                (
                    'environment_mode="separate"\nnetwork_mode="no-network"\n'
                    '[[verifier.collect]]\ncommand="cd /app && mkdir -p /logs/artifacts && '
                    'git -c safe.directory=/app show HEAD:clock-marker.txt > /logs/artifacts/marker || true"\n'
                    "[verifier.environment]\ncpus=1\nmemory_mb=1024\n"
                )
                if deep
                else ""
            )
            artifacts = 'artifacts=["/logs/artifacts"]\n' if deep else ""
            (d / "task.toml").write_text(
                'schema_version="1.1"\n' + artifacts + f'[task]\nname="smoke/clock-{kind}"\n'
                f"[agent]\ntimeout_sec=12\n[verifier]\ntimeout_sec=20\n"
                + collect
                + f'[environment]\ndocker_image="{image}"\ncpus=1\nmemory_mb=1024\n'
            )
            (d / "instruction.md").write_text(f"CLOCK_{kind.upper()}_CASE: create /tmp/clock-tool-ran and finish.")
            (d / "tests" / "test.sh").write_text(
                f"#!/bin/sh\nif grep -qx clock-smoke {'/logs/artifacts/marker' if deep else marker_file}; then n=1; else n=0; fi\n"
                'echo "$n" > /logs/verifier/reward.txt\n'
            )
            if deep:
                (d / "tests" / "Dockerfile").write_text(
                    f"FROM {image}\nCOPY test.sh /tests/test.sh\nRUN chmod +x /tests/test.sh\n"
                )
            tasks.append({"path": str(d)})
        cfg = campaign.make_config(suite, tmp_path, campaign.TEMPLATE_ASSETS, "", model, "high", 1_000_000)
        cfg.update(tasks=tasks, job_name="clock-smoke")
        cfg["verifier"] = {}
        config = tmp_path / "job.json"
        config.write_text(json.dumps(cfg))
        mock = web.Application(client_max_size=50 * 1024**2)
        mock.router.add_post("/responses", respond)
        async with TestServer(mock) as server:
            env = {
                **os.environ,
                "PYTHONPATH": str(campaign.SOURCE_DIR),
                "RSIHUB_AGENT_CLOCK": campaign.MODE,
                RATE_SNAPSHOT_ENV: (
                    f'[profiles."{model}"]\nreasoning_effort="high"\ntokens_per_second=40\n'
                    "max_output_tokens=128000\ncontext_window=1000000\n"
                ),
                "RSIHUB_CLOCK_UPSTREAM": str(server.make_url("")),
                "RSIHUB_CLOCK_CREDENTIAL": "synthetic",
                "RSIHUB_CLOCK_API_MODEL": api_model,
                "RSIHUB_CLOCK_PROXY": "",
                "HARBOR_RESOURCE_CPU_SLOTS": "4",
                "HARBOR_RESOURCE_MEMORY_MB": "4096",
                "RSIHUB_RESOURCE_LOG": str(tmp_path / "resources.log"),
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            }
            with (tmp_path / "harbor.log").open("wb") as log:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "evolve.integrations.harbor._resource_scheduler",
                    "run",
                    "--config",
                    str(config),
                    "--yes",
                    env=env,
                    cwd=campaign.SOURCE_DIR,
                    stdout=log,
                    stderr=log,
                )
                try:
                    assert await asyncio.wait_for(proc.wait(), 150) == 0
                finally:
                    if proc.returncode is None:
                        proc.terminate()
                        await proc.wait()
        trials = [json.loads(p.read_text()) for p in (tmp_path / "jobs" / "clock-smoke").glob("*/result.json")]
        assert len(trials) == 2
        for r in trials:
            score = (r.get("verifier_result") or {}).get("rewards", {}).get("reward")
            receipt = (r["agent_result"].get("metadata") or {}).get("agent_clock")
            err = (r.get("exception_info") or {}).get("exception_type")
            assert receipt is not None, (r["task_name"], err, calls, tmp_path)
            if r["task_name"].endswith("slow"):
                assert (err, score, calls["slow"]) == (None, 1, 2), (err, score, calls, tmp_path)
                assert receipt["wall_elapsed_s"] > 12 > receipt["elapsed_s"]
                assert receipt["model_reference_s"] == 2
                trajectory_path = tmp_path / "jobs" / "clock-smoke" / r["trial_name"] / "agent" / "trajectory.json"
                assert json.loads(trajectory_path.read_text())["steps"]
            else:
                assert (err, score, calls["exhaust"]) == ("AgentTimeoutError", 0, 1), (err, score, calls, tmp_path)
        print("clock smoke", [(r["task_name"], r["agent_result"]["metadata"]["agent_clock"]) for r in trials])

    asyncio.run(run())
