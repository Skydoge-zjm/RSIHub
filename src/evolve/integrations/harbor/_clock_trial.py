"""Pinned Harbor single-step integration for a main-agent reference clock."""

import asyncio
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from aiohttp import ClientSession, ClientTimeout, web
from harbor.models.trial.error_policy import ErrorPolicyOverride
from harbor.models.trial.result import StepResult, TrialResult
from harbor.trial.errors import AgentTimeoutError
from harbor.trial.single_step import SingleStepTrial
from harbor.verifier.verifier import VerifierOutputParseError

from ._clock_gateway import ClockGateway
from ._model_clock import MODE, MODEL_PROFILES, ClockExpired, ClockMeteringError, ModelClock
from ._model_selection import DEFAULT_MAX_TRANSPORT_ATTEMPTS


class ToolEvents:
    """Read the installed Codex CLI's mounted JSON event log incrementally."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.turn_complete = False

    def poll(self, clock: ModelClock) -> None:
        if not self.path.exists():
            return
        with self.path.open("rb") as f:
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                if not line.startswith(b"{"):
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if event.get("type") == "turn.completed":
                    self.turn_complete = True
                elif event.get("type") == "turn.started":
                    self.turn_complete = False
                item = event.get("item") or {}
                kind = str(item.get("type", ""))
                if "collab" in kind or "subagent" in kind:
                    clock.subagent_seen = True
                if event.get("type") in ("item.started", "item.completed") and kind not in (
                    "",
                    "agent_message",
                    "reasoning",
                    "plan",
                ):
                    clock.tool(str(item.get("id")), event["type"] == "item.started")


async def supervise(run, clock: ModelClock, directory: Path):
    events = ToolEvents(directory / "agent" / "codex.txt")
    path = directory / "agent-clock.json"
    temp = path.with_suffix(".tmp")

    def publish():
        temp.write_text(
            json.dumps({**clock.snapshot(), "agent_phase_wall_s": clock.now() - clock.started}) + "\n", encoding="utf-8"
        )
        temp.replace(path)

    work = asyncio.create_task(run)
    last = -float("inf")
    try:
        while True:
            events.poll(clock)
            clock.check()
            if work.done():
                result = work.result()
                if not clock.calls or clock.pending:
                    clock.fail("agent finished without a settled Responses request")
                    clock.check()
                return result
            if events.turn_complete and clock.final_message and not clock.pending and not clock.tools:
                # The CLI may spend several seconds flushing telemetry and copying
                # logs after the last actionable turn. Seal the proxy before cleanup.
                clock.stop()
                publish()
                try:
                    return await asyncio.wait_for(asyncio.shield(work), timeout=90)
                except TimeoutError as exc:
                    clock.error = ClockMeteringError("Codex cleanup exceeded its 90s wall limit")
                    raise clock.error from exc
            if clock.updated - last >= 1:
                publish()
                last = clock.updated
            await asyncio.wait((work,), timeout=min(0.05, clock.remaining))
    finally:
        clock.stop()
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        publish()


class ClockedSingleStepTrial(SingleStepTrial):
    def __init__(self, config, **kwargs):
        config = config.model_copy(deep=True)
        if config.user_agent or config.agent.load_trajectory:
            raise ValueError("model-rate timing expects one fresh main-agent run")
        self._socket_dir = tempfile.TemporaryDirectory(prefix="rsi-clock-")
        mount_dir = Path(self._socket_dir.name) / "client"
        mount_dir.mkdir()
        mount_dir.chmod(0o755)
        self._socket = mount_dir / "relay.sock"
        # Only this directory is visible in this task container.
        target = "/opt/rsi-inference"
        mounts = [m for m in (config.environment.mounts or []) if m["target"] != target]
        config.environment.mounts = [
            *mounts,
            {"type": "bind", "source": str(mount_dir), "target": target, "read_only": True},
        ]
        config.agent.env = {**(config.agent.env or {}), "RSIHUB_AGENT_CLOCK": MODE}
        self._valid_binary_scores = os.environ.get("EVOLVE_HARBOR_VALID_BINARY_SCORES") == "1"
        config.override_error_policy["ClockMeteringError"] = ErrorPolicyOverride(
            should_retry=self._valid_binary_scores, should_grade=False, has_valid_reward=False
        )
        self._relay: ClockGateway | None = None
        self._clock_receipt: dict[str, object] | None = None
        try:
            super().__init__(config, **kwargs)
        except BaseException:
            self._socket_dir.cleanup()
            raise

    async def run(self):
        try:
            timeout = ClientTimeout(total=6 * 3600, sock_connect=25, sock_read=610)
            async with ClientSession(timeout=timeout, trust_env=False) as client:
                self._relay = ClockGateway(
                    client,
                    os.environ["RSIHUB_CLOCK_UPSTREAM"],
                    os.environ["RSIHUB_CLOCK_CREDENTIAL"],
                    os.getenv("RSIHUB_CLOCK_PROXY"),
                    self.paths.trial_dir / "model-clock.jsonl",
                    Path(journal) if (journal := os.getenv("RSIHUB_CLOCK_JOURNAL")) else None,
                    api_model=os.getenv("RSIHUB_CLOCK_API_MODEL"),
                    max_transport_attempts=int(
                        os.getenv(
                            "RSIHUB_CLOCK_MAX_TRANSPORT_ATTEMPTS",
                            str(DEFAULT_MAX_TRANSPORT_ATTEMPTS),
                        )
                    ),
                )
                runner = web.AppRunner(self._relay.app(), access_log=None, shutdown_timeout=1)
                await runner.setup()
                try:
                    await web.UnixSite(runner, str(self._socket)).start()
                    self._socket.chmod(0o666)
                    return await super().run()
                finally:
                    await runner.cleanup()
        finally:
            self._socket_dir.cleanup()

    def _init_agent_environment(self):
        # Harbor 0.27 normally downloads logs after the phase. Mount just the
        # agent log so tool intervals and turn.completed are visible live.
        dest = str(self.agent_env_paths.agent_dir)
        mounts = [m for m in self.config.environment.mounts or [] if m["target"] != dest]
        self.config.environment.mounts = [
            *mounts,
            {"type": "bind", "source": str(self.paths.agent_dir.resolve()), "target": dest},
        ]
        super()._init_agent_environment()

    async def _run_verifier(self) -> None:
        await super()._run_verifier()
        result = self.result.verifier_result
        if self._valid_binary_scores and result is not None and (result.rewards or {}).get("reward") not in (0, 1):
            raise VerifierOutputParseError("Expected a binary DeepSWE reward")

    async def _sync_agent_output(self, target: TrialResult | StepResult) -> None:
        # Harbor only converts the native Codex trace when the context is empty.
        await super()._sync_agent_output(target)
        context = target.agent_result
        if context is not None and self._clock_receipt is not None:
            context.metadata = {**(context.metadata or {}), "agent_clock": self._clock_receipt}

    async def _run_agent_phase(self, *, timeout_sec, **kwargs):
        if not self.agent_environment.is_path_mounted(self.agent_env_paths.agent_dir, self.paths.agent_dir):
            raise ClockMeteringError("live Codex event log is unavailable")
        model = (self.config.agent.model_name or "").rsplit("/", 1)[-1]
        profile = MODEL_PROFILES.get(model)
        effort = self.config.agent.kwargs.get("reasoning_effort")
        if (
            not isinstance(effort, str)
            or profile is None
            or effort != profile.reasoning_effort
            or self._relay is None
            or timeout_sec is None
            or kwargs.get("load")
        ):
            raise ClockMeteringError("missing frozen timing profile or unsupported agent phase")
        original = self.agent.run
        relay = self._relay

        async def clocked(**arguments):
            clock = ModelClock(timeout_sec, model, effort)
            relay.clock = clock
            try:
                return await supervise(original(**arguments), clock, self.paths.trial_dir)
            finally:
                self._clock_receipt = {
                    **clock.snapshot(),
                    "agent_phase_wall_s": clock.now() - clock.started,
                }

        # Harbor retains its network, log sync, setup and verifier phase scopes.
        try:
            with patch.object(self.agent, "run", clocked):
                await super()._run_agent_phase(timeout_sec=None, **kwargs)
        except ClockExpired as exc:
            raise AgentTimeoutError(f"Agent exhausted {timeout_sec:g} reference seconds") from exc
        finally:
            finalize = getattr(self.agent, "finish_clocked_submission", None)
            if finalize is not None:
                await finalize(self.agent_environment)
