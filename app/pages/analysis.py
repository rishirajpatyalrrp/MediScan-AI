"""Image Analysis page: upload, validate, predict, explain."""
import base64

import plotly.graph_objects as go
import streamlit as st

from common import ApiError, CLASS_NAMES, disclaimer_banner, header, post_image

header("Image Analysis", "Upload a chest X-ray (PNG or JPEG, up to 10 MB)")
disclaimer_banner()
st.write("")

uploaded = st.file_uploader("Chest X-ray image", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Choose an image to begin.")
    st.stop()

data = uploaded.getvalue()
key = f"{uploaded.name}-{len(data)}"

left, right = st.columns(2)
with left:
    st.subheader("Uploaded image")
    st.image(data, caption=uploaded.name, width="stretch")

with right:
    st.subheader("Analysis")
    if st.button("Run analysis", type="primary"):
        with st.status("Analysing image...", expanded=True) as status:
            try:
                st.write("Validating the file and running the model...")
                pred = post_image("/predict", uploaded.name, data)
                st.write("Generating the Grad-CAM explanation...")
                expl = post_image("/explain", uploaded.name, data)
                st.session_state["result"] = {"key": key, "pred": pred, "expl": expl}
                status.update(label="Analysis complete", state="complete", expanded=False)
            except ApiError as err:
                st.session_state.pop("result", None)
                status.update(label="Analysis failed", state="error")
                st.error(str(err))

res = st.session_state.get("result")
if not res or res["key"] != key:
    st.stop()

pred, expl = res["pred"], res["expl"]
prob = pred["pattern_probability"]

with right:
    m1, m2 = st.columns(2)
    m1.markdown(
        '<div class="card"><div style="font-size:0.85rem;color:#4a6585">Predicted class</div>'
        f'<div style="font-size:1.35rem;font-weight:600;color:#12315c">{pred["predicted_class"]}</div></div>',
        unsafe_allow_html=True)
    m2.metric("Pattern probability", f"{prob:.1%}")
    if 0.35 <= prob <= 0.65:
        st.warning("The model is not confident about this image (probability "
                   "close to 50%). Treat this result as inconclusive.")

st.subheader("Class probabilities")
values = [pred["probabilities"][name] for name in CLASS_NAMES]
fig = go.Figure(go.Bar(
    x=values, y=CLASS_NAMES, orientation="h",
    marker_color=["#7fb3e6", "#12315c"],
    text=[f"{v:.1%}" for v in values], textposition="auto",
))
fig.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%"), height=220,
                  margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, width="stretch")

st.subheader("Grad-CAM explanation")
g1, g2 = st.columns(2)
g1.image(base64.b64decode(expl["original_png_b64"]),
         caption="Original (224 x 224)", width="stretch")
g2.image(base64.b64decode(expl["overlay_png_b64"]),
         caption="Grad-CAM overlay", width="stretch")
st.caption(expl["note"] + " Red and yellow areas influenced the prediction most.")
st.caption(f"Saved to history as analysis {pred['analysis_id']} "
           f"(model {pred['model_version']}).")