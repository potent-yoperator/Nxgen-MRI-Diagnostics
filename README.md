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

The diagram documents the project design, including alternative models that were tested and proposed development steps. 

## Repository structure

```text
Nxgen-MRI-Diagnostics/
├── app.py                 # Gradio application entry point
├── requirements.txt       # Python dependencies
├── pyproject.toml         # Package configuration
├── test_notebooks.py      # Automated notebook execution and testing
├── pipeline/              # Integrated model and analysis modules
├── P1/                    # Data parsing, model experiments and application notebooks
├── P2/                    # Data augmentation functions
├── P3/                    # Geometric properties and uncertainty analysis
├── pipeline_diagram.png   # Workflow diagram
└── README.md              # Documentation
```

Run the application from the repository root, where `app.py` and `requirements.txt` are located. See [P1/README.md](P1/README.md) for details on the pipeline methods used.

## Run in Google Colab

1. Open a new Colab notebook.
2. Select a GPU runtime (recommended).
3. Copy and execute the following code:

```python
!git clone https://github.com/potent-yoperator/Nxgen-MRI-Diagnostics.git

%cd /content/Nxgen-MRI-Diagnostics

%pip install -qqq -r requirements.txt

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

The application automatically downloads missing model checkpoints and segmentation source code, initializes the pipeline, and launches Gradio. Open the URL displayed in the output. The initial setup may take several minutes when using CMD approach. 

Upload or paste from clipboard a conventional 2D MRI image (such as PNG or JPEG) to run the analysis. Optionally, enter a Gemini API key in the interface to enable LLM interpretation and chat. No API key is needed for classification or segmentation.

## Run experiment notebooks in Google Colab

The following code was made with AI assistance (ChatGPT) to automate running and testing files. It runs the files 
requested and saves a report. It also saves all the files to the specified directory. 

1. Clone the repository and navigate to its root directory.
2. Select a GPU runtime (recommended).
3. Add `GEMINI_API_KEY` to Colab Secrets and enable notebook access.

```python
%pip install -q nbformat nbclient ipykernel

import os
from google.colab import userdata

os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
```

Run all experiment notebooks:

```python
!python test_notebooks.py
```

Alternatively, run a specific folder e.g. P1

```python
!python test_notebooks.py --parts P1
```

### Execution options

- `--parts P1 P2 P3`: Select one or more folders.
- `--notebooks P3/report_generator.ipynb`: Run specific notebooks.
- `--full`: Disable quick testing mode for P2.
- `--timeout 3600`: Maximum execution time per cell in seconds (default: 3600).
- `--output-dir test_results`: Specify the output directory.

Default output dir is `test_results/`.

Download all executed notebooks:

```python
import shutil
from google.colab import files

shutil.make_archive("test_results", "zip", "test_results")
files.download("test_results.zip")
```
**Caveat** Run `uncertainty_vs_iou.ipynb` before `report_generator.ipynb`, since report generation depends on its results. `app.py` and its integrated `pipeline` were excluded from testing since they already have their own automated run method (discussed above). 

## Data and checkpoints

- [BRISC 2025 dataset](https://www.kaggle.com/datasets/briscdataset/brisc2025)
- [Project data and research files](https://drive.google.com/drive/folders/10KGwKTI1Dsz_qcMMu-1BI5BsthOh6k35)
- [Classification checkpoints](https://drive.google.com/drive/folders/1vxG12WEvN5XWMv2DicLiKHmJWvKo-ZTi)
- [SA-TransUNet checkpoint](https://drive.google.com/drive/folders/1eUHbgVAuqDQPBty_Rz8PPsF9EIr_IwAe)

The application retrieves its required checkpoints automatically. Access to some research files not necessary for the implemenation may depend on their individual sharing permissions.

## References

1. [DINO classification reference](https://doi.org/10.3390/electronics15050952)
2. [SA-TransUNet implementation](https://github.com/mohassan5286/Brain-Tumor-Segmentation-BRISC-2025)

**Disclaimer:** This project is for research and education only, not clinical diagnosis. Do not upload identifiable patient data since the GEMINI LLM sends prompts through its API.
