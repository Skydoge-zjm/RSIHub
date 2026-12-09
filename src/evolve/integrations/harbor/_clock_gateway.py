"""One Responses endpoint per trial. Release actionable output after settlement."""

import asyncio
import json
import tempfile
import time
import uuid
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from urllib.parse import quote

from aiohttp import ClientError, ClientResponse, ClientSession, web

from ._model_clock import ClockExpired, ClockMeteringError, ModelClock
from ._model_selection import DEFAULT_MAX_TRANSPORT_ATTEMPTS

_REQUESTS = count(1)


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
        if (
            not isinstance(max_transport_attempts, int)
            or isinstance(max_transport_attempts, bool)
            or max_transport_attempts < 1
        ):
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

    async def open_response(self, body: dict, seq: int) -> ClientResponse:
        headers = {**self.headers, "Idempotency-Key": uuid.uuid4().hex}
        # Alternate routes so an unhealthy path does not consume every attempt.
        routes = tuple(
            self.proxy if self.proxy and attempt % 2 else None for attempt in range(self.max_transport_attempts)
        )
        for i, route in enumerate(routes):
            started = time.monotonic()
            route_name = "proxy" if route else "direct"
            try:
                response = await self.client.post(
                    self.endpoint, json=body, headers=headers, proxy=route, allow_redirects=False
                )
            except (ClientError, OSError, TimeoutError) as exc:
                self.note(
                    seq,
                    "transport",
                    attempt=i + 1,
                    route=route_name,
                    error=type(exc).__name__,
                    seconds=time.monotonic() - started,
                )
                if i + 1 == len(routes):
                    raise
            else:
                self.note(
                    seq,
                    "transport",
                    attempt=i + 1,
                    route=route_name,
                    status=response.status,
                    seconds=time.monotonic() - started,
                )
                if response.status not in (429, 502, 503, 504) or i + 1 == len(routes):
                    return response
                response.close()
            await asyncio.sleep(min(2**i, 30))
        raise AssertionError("no upstream route")

    async def receive(self, body: dict, spool: tempfile.SpooledTemporaryFile, seq: int) -> tuple[dict, str | None]:
        response_id = None
        with_stream = bool(body.get("stream"))
        async with await self.open_response(body, seq) as res:
            if res.status != 200:
                raise ClockMeteringError(f"upstream HTTP {res.status}")
            if not with_stream:
                packet = await res.json(content_type=None)
                spool.write(json.dumps(packet).encode())
                return packet, "application/json"
            if res.content_type != "text/event-stream":
                raise ClockMeteringError("upstream did not return a Responses event stream")
            # A single tool argument delta may exceed aiohttp's default readline limit.
            carry = bytearray()
            try:
                async for chunk in res.content.iter_any():
                    carry.extend(chunk)
                    lines = carry.split(b"\n")
                    carry = lines.pop()
                    for line in lines:
                        spool.write(line + b"\n")
                        if not line.startswith(b"data:") or line[5:].strip() in (b"", b"[DONE]"):
                            continue
                        frame = json.loads(line[5:])
                        packet = frame.get("response") or {}
                        response_id = packet.get("id") or response_id
                        if frame.get("type") in ("response.completed", "response.incomplete", "response.failed"):
                            spool.write(b"\n")
                            return packet, "text/event-stream"
            except (ClientError, OSError, TimeoutError):
                if not response_id:
                    raise
        if response_id:
            # An interrupted stream can still have a certified terminal usage record.
            # Missing stream events cannot be safely reconstructed for Codex.
            async with self.client.get(
                f"{self.endpoint}/{quote(response_id, safe='')}", headers=self.headers, allow_redirects=False
            ) as res:
                if res.status == 200:
                    packet = await res.json(content_type=None)
                    if packet.get("id") == response_id and packet.get("status") in ("completed", "incomplete"):
                        return packet, None
        raise ClockMeteringError("Responses stream ended without certified terminal usage")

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
            with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as spool:
                if body.get("stream"):
                    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    await response.prepare(req)
                receive = asyncio.create_task(self.receive(body, spool, seq))
                try:
                    while response is not None and not receive.done():
                        await asyncio.wait((receive,), timeout=10)
                        if not receive.done():
                            await response.write(b": waiting for certified model output\n\n")
                    packet, content_type = await receive
                finally:
                    receive.cancel()
                    await asyncio.gather(receive, return_exceptions=True)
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
                if content_type is None:
                    raise ClockMeteringError("usage recovered after upstream stream loss")
                if packet["usage"]["output_tokens"] == cap and clock.remaining * clock.rate < 1:
                    clock.expire()
                spool.seek(0)
                if response is None:
                    response = web.StreamResponse(headers={"Content-Type": content_type})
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
