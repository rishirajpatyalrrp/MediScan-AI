"""Database tests, run against a temporary SQLite file (never the real one)."""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import src.database as db

PROBS = {"No Pneumonia Pattern": 0.2, "Pneumonia Pattern": 0.8}


@pytest.fixture()
def temp_db(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False}
    )
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(
        db, "SessionLocal", sessionmaker(bind=engine, expire_on_commit=False)
    )
    db.init_db()
    return db


def test_add_and_get(temp_db):
    rec = temp_db.add_analysis("a.png", "Pneumonia Pattern", PROBS)
    assert rec["id"] == 1
    assert temp_db.get_analysis(1)["probabilities"] == PROBS
    assert temp_db.count_analyses() == 1


def test_filename_is_sanitised(temp_db):
    rec = temp_db.add_analysis("some/folder/scan.png", "x", PROBS)
    assert rec["image_filename"] == "scan.png"


def test_list_is_newest_first(temp_db):
    for n in range(3):
        temp_db.add_analysis(f"{n}.png", "x", PROBS)
    assert [r["id"] for r in temp_db.list_analyses()] == [3, 2, 1]


def test_delete(temp_db):
    rec = temp_db.add_analysis("a.png", "x", PROBS)
    assert temp_db.delete_analysis(rec["id"]) is True
    assert temp_db.get_analysis(rec["id"]) is None
    assert temp_db.delete_analysis(rec["id"]) is False