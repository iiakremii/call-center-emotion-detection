"""WebSocket channel that streams a call's analysis progress to the browser.

NOTE: kept unauthenticated for the demo (it only emits progress for a call_id). For
production, pass the JWT as a ?token= query param and validate it before accept()."""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..pipeline_bridge import hub

router = APIRouter()


@router.websocket("/ws/calls/{call_id}")
async def ws_call(websocket: WebSocket, call_id: int):
    await websocket.accept()
    await hub.register(call_id, websocket)
    try:
        while True:
            # We don't expect client messages; this just keeps the socket open.
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await hub.unregister(call_id, websocket)
