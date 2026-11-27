"""Home dashboard: branding, overview, usage numbers, recent activity."""
import pandas as pd
import streamlit as st

from common import ApiError, disclaimer_banner, get_health, get_history, header

header("MediScan AI", "Intelligent Medical Image Analysis Assistant")
disclaimer_banner()
st.write("")

try:
    health = get_health()
    history = get_history(limit=500)
except ApiError as err:
    st.error(str(err))
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Analyses performed", len(history))
col2.metric("Model version", health["model_version"])
col3.metric("Compute device", health["device"].upper())

st.subheader("Project overview")
st.write(
    "MediScan AI classifies chest X-ray images as showing or not showing a "
    "pneumonia-associated lung opacity pattern. It uses a DenseNet121 network "
    "fine-tuned on the RSNA Pneumonia Detection Challenge data, and explains each "
    "prediction with a Grad-CAM heatmap. It is a student research project built to "
    "demonstrate deep learning, explainable AI, and full-stack development."
)

st.subheader("Recent activity")
if history:
    rows = [
        {
            "Time (UTC)": h["created_at"].replace("T", " ")[:16],
            "File": h["image_filename"],
            "Result": h["predicted_class"],
            "Pattern probability": f'{h["probabilities"].get("Pneumonia Pattern", 0):.1%}',
        }
        for h in history[:5]
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
else:
    st.caption("No analyses yet. Open Image Analysis to run one.")