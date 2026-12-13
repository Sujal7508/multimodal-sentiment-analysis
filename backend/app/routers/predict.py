from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app import crud
from app.agents.graph import sentiment_graph
from app.db import get_db
from app.schemas import ModalityResult, PredictResponse, TextIn
from app.storage import upload_media

router = APIRouter(prefix="/api/v1/predict", tags=["predict"])

MAX_UPLOAD = 10 * 1024 * 1024
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
AUDIO_TYPES = {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/webm", "audio/ogg"}


async def _read(file: UploadFile | None, allowed: set[str]) -> bytes | None:
    if file is None:
        return None
    if file.content_type not in allowed:
        raise HTTPException(415, f"unsupported content type {file.content_type}")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large")
    return data


def _run_and_store(db: Session, text, image, audio, image_name, audio_name, explain) -> PredictResponse:
    if not (text or image or audio):
        raise HTTPException(422, "provide at least one of text, image, audio")
    state = sentiment_graph.invoke({"text": text, "image": image, "audio": audio, "explain": explain})
    pred = crud.create_prediction(
        db,
        text=text,
        image_key=upload_media(image, "image", image_name) if image else None,
        audio_key=upload_media(audio, "audio", audio_name) if audio else None,
        modalities=list(state["per_modality"]),
        label=state["label"],
        confidence=state["confidence"],
        scores=state["fused"],
        explanation=state.get("explanation"),
    )
    per_modality = [
        ModalityResult(modality=m, label=max(s, key=s.get), scores=s) for m, s in state["per_modality"].items()
    ]
    return PredictResponse.model_validate({**pred.__dict__, "per_modality": per_modality})


@router.post("/text", response_model=PredictResponse)
def predict_text(body: TextIn, explain: bool = False, db: Session = Depends(get_db)):
    return _run_and_store(db, body.text, None, None, None, None, explain)


@router.post("/multimodal", response_model=PredictResponse)
async def predict_multimodal(
    text: str | None = Form(None),
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
    explain: bool = Form(False),
    db: Session = Depends(get_db),
):
    img = await _read(image, IMAGE_TYPES)
    aud = await _read(audio, AUDIO_TYPES)
    return _run_and_store(
        db, text or None, img, aud, image.filename if image else None, audio.filename if audio else None, explain
    )
