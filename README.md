---
title: Nxgen Diagnostics
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
---

# Nxgen Diagnostics: Brain Tumor MRI Analysis

An educational research project for brain tumor classification and segmentation using T1-weighted MRI images from the BRISC 2025 dataset.

## Overview

- **Classification:** A frozen DINO vision transformer extracts image features, and a trained SVM classifies them as glioma, meningioma, pituitary tumor, or no tumor.
- **Segmentation:** A pretrained SA-TransUNet generates tumor masks for tumor-positive predictions.
- **Analysis:** The Gradio interface displays the predicted class, SVM decision scores (not probabilities), segmentation masks, overlays, and geometric properties.
- **Optional LLM:** Gemini provides an interpretation of experimental outputs and answers follow-up questions.

EfficientNetB3 with an MLP head and DINO with an MLP head were evaluated as alternative classifiers but are not used in the deployed pipeline.

## Pipeline workflow

![Brain tumor MRI pipeline](pipeline_diagram.png)

The diagram documents the project design, including alternative models and proposed development steps. Its progress annotations reflect the time it was created.

## Repository structure

```text
Nxgen-MRI-Diagnostics/
├── app.py                 # Gradio application entry point
├── requirements.txt       # Python dependencies
├── pyproject.toml         # Package configuration
├── pipeline/              # Integrated model and analysis modules
├── P1/                    # Data parsing, model experiments and application notebooks
├── P2/                    # Project component 2
├── P3/                    # Project component 3
├── pipeline_diagram.png   # Workflow diagram
└── README.md              # Project documentation
```

Run the application from the repository root, where `app.py` and `requirements.txt` are located. See [P1/README.md](P1/README.md) for details on the P1 notebooks.

## Run in Google Colab

1. Open a new Colab notebook.
2. Select a GPU runtime (recommended).
3. Copy and execute the following code:

```python
!git clone https://github.com/potent-yoperator/Nxgen-MRI-Diagnostics.git

%cd /content/Nxgen-MRI-Diagnostics

%pip install -q -r requirements.txt

%env GRADIO_SHARE=True

!python app.py
```

The application remains available while the Colab runtime is active.

## Run on Windows (CMD)

Prerequisites: Git and Python 3.12.

Open Command Prompt (CMD) and run:

```cmd
git clone https://github.com/potent-yoperator/Nxgen-MRI-Diagnostics.git

cd Nxgen-MRI-Diagnostics

py -3.12 -m venv .venv

.venv\Scripts\activate.bat

python -m pip install -r requirements.txt

set GRADIO_SHARE=True

python app.py
```

## Using the application

The application automatically downloads missing model checkpoints and segmentation source code, initializes the pipeline, and launches Gradio. Open the URL displayed in the output. The initial setup may take several minutes.

Upload a conventional 2D MRI image (such as PNG or JPEG) to run the analysis. Optionally, enter a Gemini API key in the interface to enable LLM interpretation and chat. No API key is needed for classification or segmentation.

For local-only access on Windows, set `GRADIO_SHARE=False` instead. A shared Gradio URL may be publicly accessible.

## Data and checkpoints

- [BRISC 2025 dataset](https://www.kaggle.com/datasets/briscdataset/brisc2025)
- [Project data and research files](https://drive.google.com/drive/folders/10KGwKTI1Dsz_qcMMu-1BI5BsthOh6k35)
- [Classification checkpoints](https://drive.google.com/drive/folders/1vxG12WEvN5XWMv2DicLiKHmJWvKo-ZTi)
- [SA-TransUNet checkpoint](https://drive.google.com/drive/folders/1eUHbgVAuqDQPBty_Rz8PPsF9EIr_IwAe)

The standalone application retrieves its required checkpoints automatically. Access to additional research files may depend on their individual sharing permissions.

## References

1. [DINO classification reference](https://doi.org/10.3390/electronics15050952)
2. [SA-TransUNet implementation](https://github.com/mohassan5286/Brain-Tumor-Segmentation-BRISC-2025)

**Disclaimer:** This project is for research and education only, not clinical diagnosis. Do not upload identifiable patient data. If Gemini is enabled, analysis text and questions are sent to the external API.
