"""Shared helpers for the Streamlit app: API client, styling, disclaimer."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # lets pages import config.py from the project root

import requests
import streamlit as st

import config

API_URL = os.environ.get("MEDISCAN_API_URL", f"http://{config.API_HOST}:{config.API_PORT}")
DISCLAIMER = config.DISCLAIMER
CLASS_NAMES = config.CLASS_NAMES
TIMEOUT = 60

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
h1, h2, h3 {color: #12315c;}
.card {background: #eaf3fc; border-radius: 14px; padding: 1.1rem 1.3rem;
       border: 1px solid #d3e4f6; margin-bottom: 1rem;}
.disclaimer {background: #fff4e5; border-left: 5px solid #e8a23a; border-radius: 8px;
             padding: 0.8rem 1rem; color: #5a3b00; font-size: 0.92rem;}
[data-testid="stMetric"] {background: #eaf3fc; border-radius: 14px;
             padding: 0.9rem 1.1rem; border: 1px solid #d3e4f6;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def disclaimer_banner() -> None:
    st.markdown(f'<div class="disclaimer"><b>Disclaimer:</b> {DISCLAIMER}</div>',
                unsafe_allow_html=True)


def card(html: str) -> None:
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)


class ApiError(Exception):
    """Raised when the backend is unreachable or returns an error."""


def _request(method: str, path: str, **kwargs):
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs)
    except requests.RequestException as err:
        raise ApiError(
            "Cannot reach the MediScan API. Is the backend running on "
            f"{API_URL}?") from err
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise ApiError(str(detail))
    return resp.json()


def get_health():
    return _request("GET", "/health")


def get_metrics():
    return _request("GET", "/metrics")


def get_history(limit: int = 100):
    return _request("GET", "/history", params={"limit": limit})


def delete_history(analysis_id: int):
    return _request("DELETE", f"/history/{analysis_id}")


def post_image(path: str, filename: str, data: bytes):
    return _request("POST", path, files={"file": (filename, data)})