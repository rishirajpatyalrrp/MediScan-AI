"""About page: objective, stack, dataset, model, limitations, disclaimer."""
import streamlit as st

from common import disclaimer_banner, header

header("About MediScan AI", "Project objective, method, and limitations")
disclaimer_banner()

st.subheader("Project objective")
st.markdown("""
MediScan AI is an educational and research prototype that analyses chest X-ray
images and predicts whether they show a pattern associated with pneumonia. It
demonstrates deep learning, computer vision, explainable AI (Grad-CAM), a REST
backend, and a web dashboard working together.
""")

st.subheader("Technology stack")
st.markdown("""
- **Model:** PyTorch, Torchvision, DenseNet121 transfer learning
- **Explainability:** Grad-CAM, implemented from scratch
- **Backend:** FastAPI and Uvicorn, with Pydantic validation
- **Frontend:** Streamlit and Plotly
- **Storage:** SQLite via SQLAlchemy (results only, never images)
- **Tooling:** Python 3.12, Git
""")

st.subheader("Dataset")
st.markdown("""
The model was trained on the **RSNA Pneumonia Detection Challenge** data from
Kaggle (26,684 labelled chest X-rays in DICOM format). Each patient is labelled
positive if radiologists marked at least one pneumonia-consistent lung opacity.
About 22.5% of patients are positive.

The data was split by patient into training (18,678), validation (4,003) and
test (4,003) sets, keeping the same positive rate in each. The test set was used
only once, for the final evaluation. The dataset is used under the competition
rules on Kaggle and is not included in this repository.
""")

st.subheader("Model architecture and training")
st.markdown("""
- DenseNet121 with ImageNet pretrained weights (about 7.0 million parameters)
- New one-output classification head with dropout (0.3)
- Input: 224 x 224 images, ImageNet normalisation
- Augmentation on training data only: small crops, rotations, brightness and
  contrast changes
- Loss: binary cross-entropy with logits, positive class weighted about 3.44 to
  handle class imbalance
- AdamW optimiser; two stages (head only, then full fine-tuning)
- Learning-rate reduction on plateau and early stopping; the best epoch by
  validation AUC was kept
""")

st.subheader("Research limitations")
st.markdown("""
- Labels reflect radiologist-marked opacities, not confirmed diagnoses.
- The negative class mixes normal images with other abnormalities.
- Results come from one dataset and one split, with no external validation.
- Precision is modest, so many flagged images are false alarms.
- Grad-CAM shows model attention, not disease location, and was not checked
  against the radiologists' boxes.
""")

st.subheader("Medical disclaimer")
st.warning("""
MediScan AI is an experimental educational prototype. It is NOT a medical device,
has not been clinically validated, and must not be used for diagnosis, screening,
or treatment decisions. Always consult a qualified healthcare professional.
""")