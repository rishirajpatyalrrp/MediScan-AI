"""Analysis History page: browse past results and delete records."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (ApiError, CLASS_NAMES, delete_history, disclaimer_banner,
                    get_history, header)

header("Analysis History", "Results of previous analyses (images are never stored)")
disclaimer_banner()
st.write("")

try:
    history = get_history(limit=500)
except ApiError as err:
    st.error(str(err))
    st.stop()

if not history:
    st.info("No analyses yet. Run one on the Image Analysis page.")
    st.stop()

POSITIVE = CLASS_NAMES[1]

rows = [
    {
        "ID": h["id"],
        "Time (UTC)": h["created_at"].replace("T", " ")[:19],
        "File": h["image_filename"],
        "Result": h["predicted_class"],
        "Pattern probability": f'{h["probabilities"].get(POSITIVE, 0):.1%}',
        "Status": h["status"],
    }
    for h in history
]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption(f"{len(history)} record(s), newest first.")

st.subheader("Review a record")
chosen = st.selectbox("Select an analysis ID", [h["id"] for h in history])
rec = next(h for h in history if h["id"] == chosen)

st.markdown(
    f"- **File:** {rec['image_filename']}\n"
    f"- **Time (UTC):** {rec['created_at'].replace('T', ' ')[:19]}\n"
    f"- **Result:** {rec['predicted_class']}\n"
    f"- **Model version:** {rec['model_version']}\n"
    f"- **Status:** {rec['status']}"
)

if rec["probabilities"]:
    values = [rec["probabilities"].get(name, 0) for name in CLASS_NAMES]
    fig = go.Figure(go.Bar(
        x=values, y=CLASS_NAMES, orientation="h",
        marker_color=["#7fb3e6", "#12315c"],
        text=[f"{v:.1%}" for v in values], textposition="auto",
    ))
    fig.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%"), height=200,
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

st.subheader("Delete this record")
confirm = st.checkbox(f"I want to permanently delete analysis {chosen}")
if st.button("Delete record", disabled=not confirm):
    try:
        delete_history(chosen)
        st.toast(f"Deleted analysis {chosen}")
        st.rerun()
    except ApiError as err:
        st.error(str(err))