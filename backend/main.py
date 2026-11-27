"""MediScan AI API: app setup, logging, CORS, health and metrics endpoints."""
import json
import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import config
from backend.schemas import HealthResponse
from backend.routes import explain, history, predict
from src.database import init_db

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("mediscan.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # create the SQLite tables if needed
    logger.info("MediScan API started (model version %s)", config.MODEL_VERSION)
    yield


app = FastAPI(
    title="MediScan AI API",
    description=(
        "Experimental chest X-ray pneumonia-pattern analysis. "
        + config.DISCLAIMER
    ),
    version=config.MODEL_VERSION,
    lifespan=lifespan,
)

# Only the local Streamlit app may call the API from a browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

app.include_router(predict.router)
app.include_router(explain.router)
app.include_router(history.router)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    """Is the API up, and is the trained model file present?"""
    return HealthResponse(
        status="ok",
        model_version=config.MODEL_VERSION,
        model_file_present=(config.MODELS_DIR / "best_model.pth").exists(),
        device="cuda" if torch.cuda.is_available() else "cpu",
        disclaimer=config.DISCLAIMER,
    )


@app.get("/metrics", tags=["system"])
def metrics():
    """Model evaluation metrics saved by run_evaluation.py."""
    path = config.OUTPUTS_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(
            status_code=404, detail="Metrics not found. Run run_evaluation.py first."
        )
    return json.loads(path.read_text())