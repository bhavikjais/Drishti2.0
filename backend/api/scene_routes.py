"""Scene AI: the on/off switch, and questions about one picture.

    GET  /api/live/scene                              is it on, and how is it doing
    PUT  /api/live/scene                              switch it on or off
    POST /api/live/cameras/{id}/scene/frame           keep the picture on screen now
    GET  /api/live/cameras/{id}/scene/frame/{frame}   that picture
    POST /api/live/cameras/{id}/scene/ask             ask about it, or about an alert's snapshot
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.api.auth import ADMIN, OPERATOR, User, require_role
from backend.config import get_config
from backend.live.camera_manager import camera_manager
from backend.live.scene_ai import SceneAI, SceneBusy, SceneError, SceneUnavailable

router = APIRouter(prefix="/api/live", tags=["live"])
scene_ai = SceneAI(get_config().scene, camera_manager)
CAN_ASK = Depends(require_role(ADMIN, OPERATOR))


class Switch(BaseModel):
    enabled: bool


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=300)
    frame_id: str | None = None
    bundle_id: str | None = None

    @field_validator("question", mode="before")
    @classmethod
    def _tidy(cls, value):
        return " ".join(value.split()) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _one_picture(self):
        if bool(self.frame_id) == bool(self.bundle_id):
            raise ValueError("give frame_id or bundle_id")
        return self


def _require(camera_id: str) -> None:
    if camera_manager.get(camera_id) is None:
        raise HTTPException(404, "camera not found")


@router.get("/scene")
def scene_status() -> dict:
    return scene_ai.status()


@router.put("/scene")
def switch_scene(req: Switch, _: User = CAN_ASK) -> dict:
    try:
        scene_ai.set_enabled(req.enabled)
    except SceneUnavailable as exc:
        raise HTTPException(409, str(exc)) from exc
    return scene_ai.status()


@router.post("/cameras/{camera_id}/scene/frame", status_code=201)
def freeze_frame(camera_id: str, _: User = CAN_ASK) -> dict:
    _require(camera_id)
    try:
        return {"frame_id": scene_ai.freeze(camera_id)}
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/cameras/{camera_id}/scene/frame/{frame_id}", include_in_schema=False)
def frozen_frame(camera_id: str, frame_id: str) -> FileResponse:
    _require(camera_id)
    try:
        return FileResponse(scene_ai.frame_path(camera_id, frame_id), media_type="image/jpeg")
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


# Plain def: runs on a worker thread, so waiting for the model never holds up
# the event loop serving camera streams and alarms.
@router.post("/cameras/{camera_id}/scene/ask")
def ask_scene(camera_id: str, req: Question, user: User = CAN_ASK) -> dict:
    _require(camera_id)
    try:
        record = scene_ai.ask(camera_id, req.question, asked_by=user.username,
                              frame_id=req.frame_id, bundle_id=req.bundle_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except SceneBusy as exc:
        raise HTTPException(429, str(exc)) from exc
    except SceneError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"event_id": record["event_id"], **record["data"]}
