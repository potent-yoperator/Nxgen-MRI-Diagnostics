# Nxgen MRI Diagnostics

# pipeline modules

Import the package, not individual scripts via a working-directory change.

```python
from pipeline.dino import DINOFeatureExtractor
from pipeline.dino_svm import DINOSVMClassifier
from pipeline.segmentation import SATransUNet
from pipeline.pipeline import MRIPipeline

extractor = DINOFeatureExtractor()
classifier = DINOSVMClassifier("/path/to/dino_svm_final.pkl", extractor)
segmenter = SATransUNet("/path/to/best_model.pth", "/path/to/Brain-Tumor-Segmentation-BRISC-2025")
pipeline = MRIPipeline(classifier, segmenter)
result = pipeline.predict("/path/to/mri.jpg")
```

Install requirements in a suitable Python environment. Model checkpoints are not included in the
source repo; use the original Drive checkpoints, and only load trusted pickle/PyTorch files.
The segmentation architecture is external:
`git clone https://github.com/mohassan5286/Brain-Tumor-Segmentation-BRISC-2025.git`
Install its dependencies as well, and pass its path explicitly. No training or checkpoint
downloads occur automatically on import. DINO weights may download at construction.
The original Google GenAI constraint is retained; availability not tested.

## Notebook mapping

These files are equivalent to their .ipynb counterparts. They were modularized as .py modules for ease of pipeline integration. ChatGPT Astra was used to facilitate this conversion.

* BRISC_MRI_data_parsing.ipynb -> data_parsing.py (dataset tables, CSV, named helpers)
* DINO_SVM_4classifier.ipynb -> dino.py + dino_svm.py (features, head, inference, CV and final fit)
* DINO_MLP_4classifier.ipynb -> dino_mlp.py (head, original callbacks/training, inference)
* EfficientNetB3_MLP_Binary.ipynb -> efficientnet.py (architecture, binary split, generators, inference)
* SA-TransUNet_segmentation.ipynb -> segmentation.py (checkpoint, evaluation, inference)
* LLM_Setup..ipynb -> llm.py (Gemini standard/streaming, Qwen generation and decoding)
* both P2 notebooks -> augmentation.py (10/20-degree and gamma features, fold comparison)
* geometric_properties.ipynb -> geometric_properties.py (all six functions)
* uncertainty_vs_iou.ipynb -> uncertainty.py (class probabilities, uncertainty margin, probability-enabled SVM training, IoU)
* report_generator.ipynb -> report_generator.py (fact extraction, Gemini reports, trusted links, HTML and Markdown generation)
* P2 rotation, gamma and translation notebooks -> image_transforms.py (single-image transformations and preprocessing visualization)
* DINO_SVM_4classifier.ipynb random prediction example -> examples.py (random test image selection and ground truth labels)

## Integration changes

Implementations are now in class structures to facilitate integration. Global variables are now instance attributes, paths are now inputs, and removed .ipynb specific commands e.g. magic commands %%capture. Figures and visuals removed; text stripped to the bare minimum

- **DINO**: abstracted duplicate extraction into dino.py and explicitly froze model parameters.

- **SVM/MLP:** Separated model loading, training, and prediction.

- **EfficientNet:** Added single-image inference and a configurable classification threshold.

- **SA-TransUNet:** Added single-image preprocessing and mask resizing to original image dimensions.

- **Geometry:** Added support for in-memory images and masks.

- **Gemini:** API key is now input, inputs streaming token limits, and returned generated text.

- **Qwen:** Parameterized model loading and encapsulated response decoding.

- **Augmentation:** Combined rotation and gamma experiments into one class.

- **Data parsing:** Modularized dataset parsing and CSV generation.

- **Pipeline:** Integrated classification, conditional segmentation, geometry, and optional LLM processing.

- **Dependencies:** Added package initialization and requirements.txt.

- **Uncertainty:** Added SVM class probabilities, top-two probability margins, and uncertainty flags with a cutoff of 0.5.

- **SVM probabilities:** Added support for probability-enabled checkpoints while retaining original decision scores and compatibility with previous checkpoints.

- **Conditional segmentation:** Extended segmentation to uncertain no-tumor predictions and standardized mask cleaning across geometry, visualization and reporting.

- **Report generator:** Modularized it
