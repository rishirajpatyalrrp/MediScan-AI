# MediScan AI

**Intelligent Medical Image Analysis Assistant using deep learning**

MediScan AI is an end-to-end prototype that analyses chest X-ray images and
predicts whether they show a pattern associated with pneumonia. It combines a
fine-tuned DenseNet121 classifier, Grad-CAM visual explanations, a FastAPI
backend, a SQLite history database, and a Streamlit dashboard.

> **Medical disclaimer.** MediScan AI is an experimental educational and
> research prototype. It is **not** a medical device, has **not** been
> clinically validated, and must **not** be used for diagnosis, screening, or
> treatment decisions. Always consult a qualified healthcare professional.

Author: Rishi Raj Patyal

---

## Screenshots

| Home | Image analysis |
|---|---|
| ![Home](docs/screenshots/01-home.png) | ![Image analysis](docs/screenshots/02-analysis.png) |

| History | Model performance |
|---|---|
| ![History](docs/screenshots/03-history.png) | ![Model performance](docs/screenshots/04-performance.png) |

| About |
|---|
| ![About](docs/screenshots/05-about.png) |

---

## Problem statement

Chest X-rays are one of the most common imaging tests, and reading them takes
expert time. Computer-vision models can help prioritise or double-check images,
but they must be evaluated honestly, explain what they are doing, and make their
limits clear. This project builds such a system as a learning exercise and
reports its real performance, including its weaknesses.

## Objectives

- Classify chest X-rays as showing or not showing a pneumonia-associated lung
  opacity pattern.
- Evaluate with several metrics (not accuracy alone) on a held-out test set that
  was never used for training or model selection.
- Explain each prediction with a Grad-CAM heatmap.
- Provide a validated REST API and a clean dashboard.
- Keep privacy in mind: uploaded images are never stored.

## System architecture

```
+--------------------+     HTTP      +--------------------------+
|  Streamlit app     | ------------> |  FastAPI backend         |
|  (app/dashboard.py)|               |  (backend/main.py)       |
|  5 pages           | <------------ |  /predict /explain       |
+--------------------+     JSON      |  /history /metrics       |
                                     |  /health                 |
                                     +------------+-------------+
                                                  |
                       +--------------------------+-------------------+
                       |                          |                   |
              +--------v--------+       +---------v--------+  +-------v-------+
              | src/predict.py  |       | src/gradcam.py   |  | src/database.py|
              | validation +    |       | Grad-CAM from    |  | SQLite via     |
              | DenseNet121     |       | scratch          |  | SQLAlchemy     |
              +-----------------+       +------------------+  +---------------+
```

The Streamlit app never loads the model itself. It calls the API, so the
frontend and backend can be run, tested, and deployed separately.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Deep learning | PyTorch, Torchvision, DenseNet121 (transfer learning) |
| Computer vision | OpenCV, Pillow, NumPy, pydicom |
| Explainability | Grad-CAM (implemented in `src/gradcam.py`) |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, Plotly |
| Database | SQLite, SQLAlchemy |
| Testing | pytest |

Tested with Python 3.12, PyTorch 2.14.1 (CUDA 13.0 build), Torchvision 0.29.1,
FastAPI 0.165.0, Streamlit 1.67.0, and SQLAlchemy 2.1.9.

## Dataset

**RSNA Pneumonia Detection Challenge** (Kaggle, 2018).

- 26,684 labelled training chest X-rays, one image per patient, in DICOM format
  (1024 x 1024, 8-bit).
- `stage_2_train_labels.csv` gives a bounding box for each marked opacity and a
  `Target` value (1 = a pneumonia-consistent lung opacity was marked, 0 = none).
  A patient can have several boxes, so the label used here is the maximum
  `Target` per patient.
- `stage_2_detailed_class_info.csv` splits the negatives into *Normal* and
  *No Lung Opacity / Not Normal*. Both are kept in the negative class, which
  makes the task harder but more realistic.
- Class balance: 6,012 positive (22.5%) and 20,672 negative (77.5%).
- The test images in the competition download have no public labels, so they
  are not used. Training, validation, and test sets are all built from the
  labelled training set.

**Splits (by patient, stratified, seed 42):** 18,678 training, 4,003 validation,
4,003 test patients, each with a 22.5% positive rate. The code asserts that no
patient appears in two splits.

### Data licence and attribution

The images come from the NIH chest X-ray database and were annotated for the
challenge by RSNA together with the Society of Thoracic Radiology and MD.ai.
RSNA states that the datasets and annotations may be used for academic research
and education, and for other purposes, provided its attribution requirements are
met. See the
[RSNA challenge page](https://www.rsna.org/education/ai-resources-and-training/ai-image-challenge/rsna-pneumonia-detection-challenge-2018)
and the competition rules on
[Kaggle](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/rules).

**The dataset is not included in this repository.** Download it yourself from
Kaggle after accepting the competition rules.

## Methodology

**Preprocessing.** DICOM pixels are converted to 8-bit grayscale (inverted
images are flipped), replicated to three channels, resized to 224 x 224, and
normalised with ImageNet statistics.

**Augmentation (training data only).** Small random crops, rotations of up to
10 degrees, and brightness/contrast jitter. Horizontal flips are deliberately
not used, because they are anatomically unrealistic for chest X-rays.

**Model.** DenseNet121 with ImageNet pretrained weights (about 6.95 million
parameters). The classifier is replaced by dropout (0.3) and a single-output
linear layer producing one logit.

**Class imbalance.** `BCEWithLogitsLoss` with `pos_weight = 3.44` (negatives
divided by positives, computed from the training set only).

**Training.** Two stages, with mixed-precision (AMP) on GPU:

1. Head only (backbone frozen): 2 epochs, AdamW, learning rate 1e-3.
2. Full fine-tuning: up to 15 epochs, AdamW, learning rate 1e-4, halved when
   validation AUC plateaus, with early stopping (patience 4).

The checkpoint with the best **validation** AUC was kept (epoch 6, validation
AUC 0.882). Training stopped at epoch 10, taking about 17 minutes on an NVIDIA
RTX 4050 Laptop GPU (6 GB).

**Explainability.** Grad-CAM weights the last convolutional feature maps by the
gradient of the pneumonia logit, keeps the positive part, and overlays the result
as a heatmap. The heatmap shows where the model's attention was concentrated. It
is **not** proof of where disease is.

## Evaluation results

Results on the held-out test set of **4,003 patients**, which was used once,
after the model and decision threshold were fixed. The threshold (0.5) is the
default. A threshold tuned on the validation set (0.498) gives almost identical
results.

| Metric | Value |
|---|---|
| ROC-AUC | 0.888 |
| Sensitivity (recall) | 0.822 |
| Specificity | 0.787 |
| Precision | 0.528 |
| F1-score | 0.643 |
| Accuracy | 0.794 |

Confusion matrix (rows = actual, columns = predicted):

|  | Predicted: no pattern | Predicted: pattern |
|---|---|---|
| **Actual: no pattern** | 2,439 | 662 |
| **Actual: pattern** | 161 | 741 |

![Confusion matrix](docs/results/confusion_matrix.png)
![ROC curve](docs/results/roc_curve.png)
![Training curves](docs/results/training_curves.png)

**How to read this.** Accuracy alone is misleading because 77.5% of patients are
negative. The model catches about 82% of positive cases but also raises many
false alarms: only about half of the images it flags are true positives. Training
loss kept falling after epoch 6 while validation loss rose, which is a sign of
overfitting. Early stopping kept the best epoch.

The raw numbers are in [`docs/results/metrics.json`](docs/results/metrics.json).
Informal Grad-CAM checks on four test images
([`gradcam_demo.png`](docs/results/gradcam_demo.png)) showed attention that was
often centred on the chest but sometimes fell on non-lung regions such as
shoulders, a corner marker, or a round object.

## Installation

These steps are for Windows PowerShell. Adjust the activate command on other
systems.

```powershell
git clone https://github.com/<your-username>/MediScan-AI.git
cd MediScan-AI
python -m venv venv
venv\Scripts\Activate.ps1
```

Install PyTorch first, using the command from
[pytorch.org](https://pytorch.org/get-started/locally/) that matches your
hardware (CPU or CUDA), then the remaining packages:

```powershell
python -m pip install -r requirements.txt
```

Check the setup:

```powershell
python verify_setup.py
```

### Get the data and train the model

1. Accept the rules and download the RSNA data from Kaggle.
2. Extract it so that `data/rsna/` contains `stage_2_train_images/`,
   `stage_2_train_labels.csv`, and `stage_2_detailed_class_info.csv`.
3. Train (creates `models/best_model.pth` and `outputs/history.json`):

```powershell
python -m src.train
```

4. Evaluate once on the test set (creates `outputs/metrics.json` and the plots):

```powershell
python run_evaluation.py
```

The trained weights are **not** committed to this repository (`models/*.pth` is
git-ignored), so you need to train the model yourself or obtain the file
separately and place it at `models/best_model.pth`.

## Running the application

Run two programs, each in its own terminal with the virtual environment active.

```powershell
python -m uvicorn backend.main:app --port 8000
```

```powershell
streamlit run app/dashboard.py
```

Then open <http://localhost:8501>. The interactive API documentation is at
<http://127.0.0.1:8000/docs>. To point the dashboard at a different API address,
set the `MEDISCAN_API_URL` environment variable.

## API documentation

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service status, model version, device |
| GET | `/metrics` | Evaluation metrics saved by `run_evaluation.py` |
| POST | `/predict` | Upload a PNG/JPEG; returns class probabilities and saves the result |
| POST | `/explain` | Upload a PNG/JPEG; returns the original and Grad-CAM overlay (base64 PNG) |
| GET | `/history?limit=100` | Recent analyses, newest first |
| DELETE | `/history/{analysis_id}` | Delete one record |

Example:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@outputs/sample_upload.png"
```

```json
{
  "analysis_id": 1,
  "predicted_class": "Pneumonia Pattern",
  "pattern_probability": 0.54,
  "probabilities": {"No Pneumonia Pattern": 0.46, "Pneumonia Pattern": 0.54},
  "model_version": "v0.1-dev",
  "disclaimer": "..."
}
```

Error responses: `422` for an invalid file (wrong type, corrupt, empty, or too
small), `413` for a file over 10 MB, `404` for a missing record, `500` for an
internal failure.

**Safety and privacy.** Uploads are checked for size, extension, and real image
content, and are never written to disk or the database. Only a sanitised file
name, the prediction, the probabilities, the model version, and a timestamp are
stored. CORS only allows the local Streamlit address.

## Testing

```powershell
python -m pytest tests -v
```

31 tests cover preprocessing, model construction and checkpoint loading,
database operations (on a temporary database), upload validation, and the API
endpoints, including invalid uploads and a full predict, save, and delete cycle.

## Project structure

```
MediScan-AI/
  app/            Streamlit dashboard (dashboard.py, common.py, pages/)
  backend/        FastAPI app (main.py, schemas.py, routes/)
  src/            dataset, preprocessing, model, train, evaluate,
                  predict, gradcam, database
  tests/          pytest suite
  docs/           screenshots and saved results
  models/         trained weights (not committed)
  data/           dataset (not committed)
  outputs/        generated files (not committed)
  config.py       central settings
  run_evaluation.py
```

## Limitations

- **Labels are not diagnoses.** "Pneumonia pattern" means radiologists marked a
  pneumonia-consistent opacity, not that pneumonia was confirmed.
- **The negative class is mixed**, containing normal images and images with other
  abnormalities.
- **One dataset and one split.** There is no external validation on images from
  other hospitals, and no confidence intervals, so real-world performance may be
  lower.
- **Modest precision.** About half of flagged images are false alarms at this
  prevalence.
- **Overfitting** appears after epoch 6.
- **Grad-CAM is coarse** (7 x 7 resolution) and was not validated against the
  radiologists' boxes. It sometimes highlights non-lung areas.
- **Not a medical device.**

## Future scope

- Check Grad-CAM against the RSNA bounding boxes to measure how well attention
  overlaps the marked regions.
- Add confidence intervals (bootstrapping) and cross-validation.
- Test on external datasets to measure generalisation.
- Try stronger regularisation, other backbones, and calibration of the output
  probabilities.
- Add model-version tracking and a deployed demo with the weights hosted
  separately.

## Acknowledgements

- RSNA, the Society of Thoracic Radiology, and MD.ai for the annotated RSNA
  Pneumonia Detection Challenge data, and the NIH Clinical Center for the
  original chest X-ray images.
- Kaggle for hosting the competition.
- Grad-CAM: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
  via Gradient-based Localization" (2017).
- DenseNet: Huang et al., "Densely Connected Convolutional Networks" (2017).

## Licence

Add a `LICENSE` file for the code before publishing (for example MIT). The
dataset has its own terms, described above.
