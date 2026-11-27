"""MediScan AI Streamlit app. Run from the project root:
streamlit run app/dashboard.py
"""
import streamlit as st

from common import inject_css

st.set_page_config(page_title="MediScan AI", page_icon=":material/medical_services:",
                   layout="wide")
inject_css()

pages = [
    st.Page("pages/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("pages/analysis.py", title="Image Analysis", icon=":material/biotech:"),
    st.Page("pages/history.py", title="History", icon=":material/history:"),
    st.Page("pages/performance.py", title="Model Performance", icon=":material/monitoring:"),
    st.Page("pages/about.py", title="About", icon=":material/info:"),
]

st.sidebar.markdown("### MediScan AI")
st.sidebar.caption("Experimental research prototype. Not for clinical use.")
st.navigation(pages).run()