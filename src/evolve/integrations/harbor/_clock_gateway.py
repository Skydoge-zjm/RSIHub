"""One Responses endpoint per trial. Release actionable output after settlement."""

import asyncio
import json
import tempfile
import time
import uuid
from datetime import UTC, datetime
from itertools import count
from pathlib import Path

from aiohttp import ClientError, ClientResponse, ClientSession, ClientTimeout, web

from ._model_clock import ClockExpired, ClockMeteringError, ModelClock
from ._model_selection import DEFAULT_MAX_TRANSPORT_ATTEMPTS

_REQUESTS = count(1)
_RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}
UPSTREAM_REQUEST_LIMIT_S = 6 * 3600
UPSTREAM_IDLE_TIMEOUT_S = 240
CODEX_STREAM_IDLE_TIMEOUT_MS = (UPSTREAM_REQUEST_LIMIT_S + 300) * 1000
_PROGRESS_EVENTS = {
    "response.created",
    "response.in_progress",
    "response.output_item.added",
    "response.output_item.done",
    "response.content_part.added",
    "response.content_part.done",
}


class _RetryableUpstreamFailure(ClockMeteringError):
    """An upstream attempt stopped before a usable response arrived."""


class ClockGateway:
    def __init__(
        self,
        client: ClientSession,
        upstream: str,
        api_key: str,
        proxy: str | None,
        journal: Path,
        suite_journal: Path | None = None,
        *,
        api_model: str | None = None,
        max_transport_attempts: int = DEFAULT_MAX_TRANSPORT_ATTEMPTS,
    ):
        if type(max_transport_attempts) is not int or max_transport_attempts < 1:
            raise ValueError("max_transport_attempts must be a positive integer")
        self.client = client
        self.endpoint = upstream.rstrip("/") + "/responses"
        self.headers = {"Authorization": "Bearer " + api_key, "api-key": api_key, "Accept-Encoding": "identity"}
        self.proxy = proxy
        self.journal = journal
        self.suite_journal = suite_journal
        self.api_model = api_model
        self.max_transport_attempts = max_transport_attempts
        self.clock: ModelClock | None = None

    def note(self, seq: int, event: str, **fields):
        line = (
            json.dumps(
                {
                    "at": datetime.now(UTC).isoformat(),
                    "seq": seq,
                    "event": event,
                    "trial": self.journal.parent.name,
                    **fields,
                }
            )
            + "\n"
        )
        for path in (self.journal, self.suite_journal):
            if path is not None:
                with path.open("a", encoding="utf-8") as file:
                    file.write(line)

    async def _read_response(self, res: ClientResponse, spool, stream: bool) -> dict:
        if not stream:
            packet = await res.json(content_type=None)
            if not isinstance(packet, dict):
                raise _RetryableUpstreamFailure("upstream response is not a JSON object")
            spool.write(json.dumps(packet).encode())
            return packet
        if res.content_type != "text/event-stream":
            raise _RetryableUpstreamFailure("upstream did not return a Responses event stream")

        # A tool argument delta may exceed aiohttp's default readline limit.
        carry = bytearray()
        loop = asyncio.get_running_loop()
        async with asyncio.timeout(UPSTREAM_IDLE_TIMEOUT_S) as idle:
            async for chunk in res.content.iter_any():
                if b"data:" in carry + chunk:
                    idle.reschedule(loop.time() + UPSTREAM_IDLE_TIMEOUT_S)
                carry.extend(chunk)
                lines = carry.split(b"\n")
                carry = lines.pop()
                for line in lines:
                    spool.write(line + b"\n")
                    if not line.startswith(b"data:") or line[5:].strip() in (b"", b"[DONE]"):
                        continue
                    frame = json.loads(line[5:])
                    if not isinstance(frame, dict):
                        raise _RetryableUpstreamFailure("upstream stream event is not a JSON object")
                    event = frame.get("type")
                    if isinstance(event, str) and (event in _PROGRESS_EVENTS or event.endswith((".delta", ".done"))):
                        idle.reschedule(loop.time() + UPSTREAM_IDLE_TIMEOUT_S)
                    if event in ("response.completed", "response.incomplete", "response.failed"):
                        packet = frame.get("response")
                        if not isinstance(packet, dict):
                            raise _RetryableUpstreamFailure("terminal stream event has no response object")
                        if packet.get("status") == "failed":
                            raise ClockMeteringError("upstream returned a failed model response")
                        spool.write(b"\n")
                        return packet
        raise _RetryableUpstreamFailure("Responses stream ended before a terminal event")

    async def receive(self, body: dict, spool, seq: int) -> dict:
        headers = {**self.headers, "Idempotency-Key": uuid.uuid4().hex}
        stream = bool(body.get("stream"))
        deadline = time.monotonic() + UPSTREAM_REQUEST_LIMIT_S
        for index in range(self.max_transport_attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ClockMeteringError("upstream request wall limit reached")
            route = self.proxy if index % 2 else None
            fields = {"attempt": index + 1, "route": "proxy" if route else "direct"}
            phase = "response_headers"
            started = time.monotonic()
            timeout = ClientTimeout(
                total=remaining,
                sock_connect=min(25, remaining),
                sock_read=min(UPSTREAM_IDLE_TIMEOUT_S, remaining),
            )
            spool.seek(0)
            spool.truncate(0)
            try:
                # A peer may keep a request alive with comments without ever sending headers.
                async with asyncio.timeout(UPSTREAM_IDLE_TIMEOUT_S):
                    response = await self.client.post(
                        self.endpoint,
                        json=body,
                        headers=headers,
                        proxy=route,
                        allow_redirects=False,
                        timeout=timeout,
                    )
                async with response as res:
                    self.note(seq, "transport", status=res.status, seconds=time.monotonic() - started, **fields)
                    phase = "http_status"
                    if res.status in _RETRYABLE_STATUSES:
                        raise _RetryableUpstreamFailure(f"upstream HTTP {res.status}")
                    if res.status != 200:
                        raise ClockMeteringError(f"upstream HTTP {res.status}")
                    phase = "response_body"
                    packet = await self._read_response(res, spool, stream)
                    usage = packet.get("usage")
                    output_tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
                    if packet.get("status") == "failed":
                        raise ClockMeteringError("upstream returned a failed model response")
                    if packet.get("status") in ("completed", "incomplete") and (
                        type(output_tokens) is not int or not 0 <= output_tokens <= body["max_output_tokens"]
                    ):
                        raise _RetryableUpstreamFailure("upstream response lacks valid output token usage")
                    return packet
            except (_RetryableUpstreamFailure, ClientError, OSError, TimeoutError, ValueError) as exc:
                error = str(exc) if isinstance(exc, _RetryableUpstreamFailure) else type(exc).__name__
                if phase == "response_headers":
                    self.note(seq, "transport", error=error, seconds=time.monotonic() - started, **fields)
                remaining = deadline - time.monotonic()
                delay = 2 ** min(index, 4)
                retrying = index + 1 < self.max_transport_attempts and remaining > delay
                self.note(seq, "attempt_failed", phase=phase, error=error, retrying=retrying, **fields)
                if not retrying:
                    raise ClockMeteringError(f"upstream {phase} failed after {index + 1} attempt(s): {error}") from exc
                await asyncio.sleep(delay)
        raise AssertionError("positive attempt limit must return or raise")

    async def inference(self, req: web.Request) -> web.StreamResponse:
        if req.headers.get("Authorization") != "Bearer trial-local" and req.headers.get("api-key") != "trial-local":
            raise web.HTTPUnauthorized()
        clock = self.clock
        if clock is None or clock.stopped is not None:
            raise web.HTTPGone(text="agent clock is closed")
        body = await req.json()
        cap = None
        packet = {}
        response = None
        settled = False
        phase = "request"
        seq = next(_REQUESTS)
        started = time.monotonic()
        try:
            cap = clock.begin(body, clock.profile.max_output_tokens)
            api_model = self.api_model or clock.model
            self.note(
                seq,
                "start",
                model=clock.model,
                api_model=api_model,
                effort=clock.effort,
                max_output_tokens=cap,
                max_transport_attempts=self.max_transport_attempts,
            )
            body["model"] = api_model
            body["max_output_tokens"] = cap
            phase = "upstream"
            with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as spool:
                if body.get("stream"):
                    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    phase = "downstream"
                    await response.prepare(req)
                    phase = "upstream"
                receive = asyncio.create_task(self.receive(body, spool, seq))
                try:
                    while response is not None and not receive.done():
                        await asyncio.wait((receive,), timeout=10)
                        if not receive.done():
                            phase = "downstream"
                            await response.write(b": waiting for certified model output\n\n")
                            phase = "upstream"
                    packet = await receive
                finally:
                    receive.cancel()
                    await asyncio.gather(receive, return_exceptions=True)
                phase = "settlement"
                if packet.get("status") not in ("completed", "incomplete"):
                    raise ClockMeteringError("upstream did not complete generation")
                clock.settle(packet.get("usage"), cap)
                settled = True
                items = packet.get("output") or []
                clock.final_message = (
                    packet["status"] == "completed"
                    and any(
                        x.get("type") == "message"
                        and x.get("role") == "assistant"
                        and x.get("phase") in (None, "final_answer")
                        for x in items
                    )
                    and all(x.get("type") in ("message", "reasoning") for x in items)
                )
                if packet["usage"]["output_tokens"] == cap and clock.remaining * clock.rate < 1:
                    clock.expire()
                phase = "downstream"
                spool.seek(0)
                if response is None:
                    response = web.StreamResponse(headers={"Content-Type": "application/json"})
                    await response.prepare(req)
                while chunk := spool.read(65536):
                    clock.check()
                    await response.write(chunk)
                await response.write_eof()
                return response
        except (ClockExpired, ClockMeteringError, ClientError, OSError, TimeoutError, ValueError) as exc:
            if settled and isinstance(exc, (ConnectionResetError, ClientError)) and clock.error is None:
                # Codex may close immediately after reading response.completed.
                if response is not None:
                    return response
            if clock.error is None:
                clock.fail(str(exc) if isinstance(exc, ClockMeteringError) else type(exc).__name__)
            if response is not None and response.prepared:
                response.force_close()
                return response
            return web.json_response({"error": {"message": str(clock.error or "agent phase closed")}}, status=409)

        finally:
            facts = clock.snapshot()
            facts["metering_status"] = facts.pop("status")
            self.note(
                seq,
                "end",
                response_id=packet.get("id"),
                reported_model=packet.get("model"),
                state=packet.get("status"),
                usage=packet.get("usage"),
                seconds=time.monotonic() - started,
                status=200 if packet else None,
                error=str(clock.error) if clock.error else None,
                failure_phase=phase if clock.error else None,
                cap=cap,
                **facts,
            )

    async def budget(self, request: web.Request) -> web.Response:
        return web.json_response(self.clock.snapshot() if self.clock else {"status": "starting"})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=50 * 1024**2)
        app.router.add_post("/v1/responses", self.inference)
        app.router.add_get("/v1/budget", self.budget)
        return app
