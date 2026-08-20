"""FastAPI event collector and SSE server for the live architecture page."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import uvicorn


ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = ROOT / "artifacts" / "agent-communication-tools.html"
history: deque[dict[str, Any]] = deque(maxlen=1000)
subscribers: set[asyncio.Queue] = set()
app = FastAPI(title="Agent Live Visualization", docs_url=None, redoc_url=None)


@app.get("/")
async def dashboard() -> FileResponse:
    return FileResponse(DASHBOARD)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "events": len(history), "subscribers": len(subscribers)}


@app.get("/history")
async def event_history() -> list[dict[str, Any]]:
    return list(history)


@app.post("/events")
async def receive_event(request: Request) -> JSONResponse:
    event = await request.json()
    if not isinstance(event, dict) or not {"component", "operation", "event_type"} <= event.keys():
        return JSONResponse({"accepted": False, "error": "Invalid event"}, status_code=422)
    history.append(event)
    for queue in tuple(subscribers):
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            # A slow browser loses old visual events rather than blocking agents.
            try:
                queue.get_nowait()
                queue.put_nowait(event)
            except Exception:
                pass
    return JSONResponse({"accepted": True})


@app.get("/stream")
async def stream(request: Request) -> StreamingResponse:
    queue: asyncio.Queue = asyncio.Queue(maxsize=200)
    subscribers.add(queue)

    async def generate():
        try:
            yield "event: connected\ndata: {}\n\n"
            while not await request.is_disconnected():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            subscribers.discard(queue)

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8010, log_level="warning")


if __name__ == "__main__":
    main()

