"""POST /predict: classify an uploaded chest X-ray."""
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

import config
from backend.schemas import PredictResponse
from src.database import add_analysis
from src.predict import InvalidImageError, predict_array, validate_and_load

router = APIRouter(tags=["analysis"])
logger = logging.getLogger("mediscan.api")


def read_upload(file: UploadFile) -> bytes:
    """Read an upload, refusing anything over the size limit."""
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)  # read at most one byte past the limit
    if len(data) > limit:
        raise HTTPException(
            status_code=413, detail=f"File is larger than {config.MAX_UPLOAD_MB} MB."
        )
    return data


@router.post("/predict", response_model=PredictResponse)
def predict(file: UploadFile = File(...)):
    """Upload a PNG/JPEG chest X-ray; returns class probabilities."""
    data = read_upload(file)
    try:
        gray = validate_and_load(data, file.filename or "")
    except InvalidImageError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    try:
        result = predict_array(gray)
    except Exception as err:  # noqa: BLE001
        logger.exception("Prediction failed")
        add_analysis(file.filename or "unknown", "n/a", {}, status="failed")
        raise HTTPException(status_code=500, detail="Prediction failed.") from err

    record = add_analysis(
        file.filename or "unknown",
        result["predicted_class"],
        result["probabilities"],
        result["model_version"],
    )
    logger.info("Analysis %d: %s (p=%.3f)", record["id"],
                result["predicted_class"], result["pattern_probability"])
    return PredictResponse(
        analysis_id=record["id"], disclaimer=config.DISCLAIMER, **result
    )