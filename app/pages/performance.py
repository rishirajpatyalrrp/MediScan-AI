"""Model Performance page: test-set metrics, confusion matrix, ROC, loss curves."""
import json

import plotly.graph_objects as go
import streamlit as st

from common import ROOT, ApiError, disclaimer_banner, get_metrics, header

header("Model Performance", "Held-out test-set results for the current model")
disclaimer_banner()
st.write("")

try:
    m = get_metrics()
except ApiError as err:
    st.error(str(err))
    st.stop()

t = m["test_default_threshold"]

st.subheader("Test-set metrics")
st.caption(
    f'{m["test_size"]} patients never used for training or model selection. '
    f'Model {m["model_version"]}, best epoch {m["best_epoch"]}, '
    f'decision threshold {t["threshold"]:.2f}.'
)
c1, c2, c3 = st.columns(3)
c1.metric("ROC-AUC", f'{t["roc_auc"]:.3f}')
c2.metric("Sensitivity (recall)", f'{t["sensitivity"]:.1%}')
c3.metric("Specificity", f'{t["specificity"]:.1%}')
c4, c5, c6 = st.columns(3)
c4.metric("Precision", f'{t["precision"]:.1%}')
c5.metric("F1-score", f'{t["f1"]:.3f}')
c6.metric("Accuracy", f'{t["accuracy"]:.1%}')
st.caption("""Accuracy alone is misleading here: only about 22% of patients are
positive, so always answering 'no pattern' would already score about 78%.""")

left, right = st.columns(2)

with left:
    st.subheader("Confusion matrix")
    cm = t["confusion_matrix"]
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=["Predicted: no pattern", "Predicted: pattern"],
        y=["Actual: no pattern", "Actual: pattern"],
        colorscale="Blues", showscale=False,
        texttemplate="%{z}", textfont=dict(size=18),
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("ROC curve")
    roc = m["roc_curve"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=roc["fpr"], y=roc["tpr"], mode="lines",
        name=f'AUC = {t["roc_auc"]:.3f}', line=dict(color="#12315c", width=3)))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Chance",
        line=dict(color="#9fb4cc", dash="dash")))
    fig.update_layout(
        height=340, xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        margin=dict(l=10, r=10, t=10, b=10), legend=dict(x=0.6, y=0.1))
    st.plotly_chart(fig, width="stretch")

st.subheader("Training and validation loss")
hist_path = ROOT / "outputs" / "history.json"
if hist_path.exists():
    hist = json.loads(hist_path.read_text())
    epochs = [h["epoch"] for h in hist]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=[h["train_loss"] for h in hist], mode="lines+markers",
        name="Training loss", line=dict(color="#12315c")))
    fig.add_trace(go.Scatter(
        x=epochs, y=[h["val_loss"] for h in hist], mode="lines+markers",
        name="Validation loss", line=dict(color="#e8a23a")))
    fig.add_vline(x=m["best_epoch"], line_dash="dot", annotation_text="saved model")
    fig.update_layout(
        height=340, xaxis_title="Epoch", yaxis_title="Loss",
        margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f'After epoch {m["best_epoch"]}, training loss kept falling while validation '
        "loss rose: the model started to overfit, so early stopping kept the "
        "weights from the best epoch."
    )
else:
    st.info("Training history file (outputs/history.json) not found.")

st.subheader("Limitations")
st.markdown(
    "- **Labels are not diagnoses.** 'Pneumonia pattern' means radiologists marked a "
    "pneumonia-consistent lung opacity, not that pneumonia was confirmed.\n"
    "- **The negative class is mixed.** It contains normal X-rays and X-rays with "
    "other abnormalities, which makes the task harder.\n"
    f"- **Many false alarms.** Precision is {t['precision']:.0%}: at this prevalence, "
    "about half of flagged images are not true positives.\n"
    "- **One dataset, one split.** There is no external validation on other "
    "hospitals' images and no confidence intervals, so real-world performance may "
    "be lower.\n"
    "- **Grad-CAM is coarse.** Heatmaps were not validated against the radiologists' "
    "boxes and sometimes highlight non-lung areas such as shoulders or image "
    "markers.\n"
    "- **Not for clinical use.** This is an educational prototype."
)

