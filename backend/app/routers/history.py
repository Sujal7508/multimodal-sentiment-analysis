from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from app import crud
from app.db import get_db
from app.schemas import PredictionOut, StatsOut

router = APIRouter(prefix="/api/v1/predictions", tags=["history"])


@router.get("", response_model=list[PredictionOut])
def list_predictions(
    limit: int = Query(20, le=100), offset: int = 0, label: str | None = None, db: Session = Depends(get_db)
):
    return crud.list_predictions(db, limit, offset, label)


@router.get("/stats", response_model=StatsOut)
def stats(db: Session = Depends(get_db)):
    counts = crud.label_counts(db)
    return StatsOut(total=sum(counts.values()), by_label=counts)


@router.get("/{pred_id}", response_model=PredictionOut)
def get_prediction(pred_id: int, db: Session = Depends(get_db)):
    pred = crud.get_prediction(db, pred_id)
    if not pred:
        raise HTTPException(404, "prediction not found")
    return pred


@router.delete("/{pred_id}", status_code=204)
def delete_prediction(pred_id: int, db: Session = Depends(get_db)):
    if not crud.delete_prediction(db, pred_id):
        raise HTTPException(404, "prediction not found")
    return Response(status_code=204)
