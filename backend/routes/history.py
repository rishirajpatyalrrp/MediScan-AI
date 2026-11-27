"""GET /history and DELETE /history/{analysis_id}."""
from fastapi import APIRouter, HTTPException, Path, Query

from backend.schemas import DeleteResponse, HistoryItem
from src.database import delete_analysis, list_analyses

router = APIRouter(tags=["history"])


@router.get("/history", response_model=list[HistoryItem])
def history(limit: int = Query(100, ge=1, le=500)):
    """Most recent analyses first."""
    return list_analyses(limit)


@router.delete("/history/{analysis_id}", response_model=DeleteResponse)
def delete_history(analysis_id: int = Path(..., ge=1)):
    if not delete_analysis(analysis_id):
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return DeleteResponse(deleted=True, id=analysis_id)