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
]

st.sidebar.markdown("### MediScan AI")
st.sidebar.caption("Experimental research prototype. Not for clinical use.")
st.navigation(pages).run()