"""POST /explain: Grad-CAM heatmap for an uploaded chest X-ray."""
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

import config
from backend.routes.predict import read_upload
from backend.schemas import ExplainResponse
from src.predict import InvalidImageError, explain_image, validate_and_load

router = APIRouter(tags=["analysis"])
logger = logging.getLogger("mediscan.api")


@router.post("/explain", response_model=ExplainResponse)
def explain(file: UploadFile = File(...)):
    """Returns the original and Grad-CAM overlay images (base64 PNG)."""
    data = read_upload(file)
    try:
        gray = validate_and_load(data, file.filename or "")
    except InvalidImageError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    try:
        result = explain_image(gray)
    except Exception as err:  # noqa: BLE001
        logger.exception("Explanation failed")
        raise HTTPException(status_code=500, detail="Explanation failed.") from err
    return ExplainResponse(disclaimer=config.DISCLAIMER, **result)