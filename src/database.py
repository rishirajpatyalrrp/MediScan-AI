"""SQLite storage for analysis history (SQLAlchemy).

Stores prediction RESULTS only. Uploaded images are never saved to disk or DB,
and only a sanitised file name is kept (no patient information).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

import config

engine = create_engine(
    f"sqlite:///{config.DB_PATH}", connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    image_filename: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    predicted_class: Mapped[str] = mapped_column(String(64))
    probabilities: Mapped[str] = mapped_column(Text)  # JSON: {"class name": prob}
    model_version: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(32), default="completed")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "image_filename": self.image_filename,
                       "created_at": self.created_at.replace(tzinfo=None).isoformat() + "Z",  # stored in UTC
            "predicted_class": self.predicted_class,
            "probabilities": json.loads(self.probabilities),
            "model_version": self.model_version,
            "status": self.status,
        }


def init_db() -> None:
    """Create the tables if they do not exist yet."""
    Base.metadata.create_all(engine)


def add_analysis(filename: str, predicted_class: str, probabilities: dict,
                 model_version: str = config.MODEL_VERSION,
                 status: str = "completed") -> dict:
    safe_name = Path(filename or "unknown").name[:255]  # strip any folder path
    with SessionLocal() as session:
        row = Analysis(
            image_filename=safe_name,
            predicted_class=predicted_class,
            probabilities=json.dumps(probabilities),
            model_version=model_version,
            status=status,
        )
        session.add(row)
        session.commit()
        return row.to_dict()


def list_analyses(limit: int = 100) -> list[dict]:
    with SessionLocal() as session:
        stmt = select(Analysis).order_by(Analysis.id.desc()).limit(limit)
        return [r.to_dict() for r in session.scalars(stmt)]


def get_analysis(analysis_id: int) -> dict | None:
    with SessionLocal() as session:
        row = session.get(Analysis, analysis_id)
        return row.to_dict() if row else None


def delete_analysis(analysis_id: int) -> bool:
    with SessionLocal() as session:
        row = session.get(Analysis, analysis_id)
        if row is None:
            return False
        session.delete(row)
        session.commit()
        return True


def count_analyses() -> int:
    with SessionLocal() as session:
        return session.scalar(select(func.count(Analysis.id))) or 0


if __name__ == "__main__":
    # Demo: python -m src.database
    init_db()
    print("Rows before:", count_analyses())
    rec = add_analysis(
        "C:\\fake\\folder\\demo_xray.png",
        "Pneumonia Pattern",
        {"No Pneumonia Pattern": 0.12, "Pneumonia Pattern": 0.88},
    )
    print("Added:", rec)
    print("Rows after add:", count_analyses())
    print("Deleted:", delete_analysis(rec["id"]))
    print("Rows after delete:", count_analyses())