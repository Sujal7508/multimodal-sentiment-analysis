from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Prediction


def create_prediction(db: Session, **fields) -> Prediction:
    obj = Prediction(**fields)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj


def list_predictions(db: Session, limit: int = 20, offset: int = 0, label: str | None = None):
    stmt = select(Prediction).order_by(Prediction.created_at.desc()).limit(limit).offset(offset)
    if label:
        stmt = stmt.where(Prediction.label == label)
    return db.scalars(stmt).all()


def get_prediction(db: Session, pred_id: int) -> Prediction | None:
    return db.get(Prediction, pred_id)


def delete_prediction(db: Session, pred_id: int) -> bool:
    obj = db.get(Prediction, pred_id)
    if not obj:
        return False
    db.delete(obj)
    db.commit()
    return True


def label_counts(db: Session) -> dict[str, int]:
    rows = db.execute(select(Prediction.label, func.count()).group_by(Prediction.label)).all()
    return {label: count for label, count in rows}
