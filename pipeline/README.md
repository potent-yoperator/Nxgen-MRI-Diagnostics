# Nxgen MRI Diagnostics 

# 

pipeline modules


Import the package, not individual scripts via a working-directory change.

```python
from pipeline.dino import DINOFeatureExtractor
from pipeline.dino\_svm import DINOSVMClassifier
from pipeline.segmentation import SATransUNet
from pipeline.pipeline import MRIPipeline

extractor = DINOFeatureExtractor()
classifier = DINOSVMClassifier("/path/to/dino\_svm\_final.pkl", extractor)
segmenter = SATransUNet("/path/to/best\_model.pth", "/path/to/Brain-Tumor-Segmentation-BRISC-2025")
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



* BRISC\_MRI\_data\_parsing.ipynb -> data\_parsing.py (dataset tables, CSV, named helpers)
* DINO\_SVM\_4classifier.ipynb -> dino.py + dino\_svm.py (features, head, inference, CV and final fit)
* DINO\_MLP\_4classifier.ipynb -> dino\_mlp.py (head, original callbacks/training, inference)
* EfficientNetB3\_MLP\_Binary.ipynb -> efficientnet.py (architecture, binary split, generators, inference)
* SA-TransUNet\_segmentation.ipynb -> segmentation.py (checkpoint, evaluation, inference)
* LLM\_Setup..ipynb -> llm.py (Gemini standard/streaming, Qwen generation and decoding)
* both P2 notebooks -> augmentation.py (10/20-degree and gamma features, fold comparison)
* geometric\_properties.ipynb -> geometric\_properties.py (all six functions)

## Integration changes



&#x20;Implementations are now in class structures to facilitate integration. Global variables are now instance attributes,  paths are now inputs, and removed .ipynb specific commands e.g. magic commands %%capture. Figures and visuals removed; text stripped to the bare minimum



\- **DINO**: abstracted duplicate extraction into dino.py and explicitly froze model parameters.

\- **SVM/MLP:** Separated model loading, training, and prediction.

\- **EfficientNet:** Added single-image inference and a configurable classification threshold.

\- **SA-TransUNet:** Added single-image preprocessing and mask resizing to original image dimensions.

\- **Geometry:** Added support for in-memory images and masks.

\- **Gemini:** API key is now input, inputs streaming token limits, and returned generated text.

\- **Qwen:** Parameterized model loading and encapsulated response decoding.

\- **Augmentation:** Combined rotation and gamma experiments into one class.

\- **Data parsing:** Modularized dataset parsing and CSV generation.

\- **Pipeline:** Integrated classification, conditional segmentation, geometry, and optional LLM processing.

\- **Dependencies:** Added package initialization and requirements.txt.













