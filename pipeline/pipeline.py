from pathlib import Path
from PIL import Image
from .geometric_properties import GeometricProperties

class MRIPipeline:
    """Coordinate already-loaded model components; no training or network calls on import."""

    def __init__(self, classifier, segmenter=None, geometry=None, llm=None, binary_classifier=None):
        self.classifier = classifier
        self.segmenter = segmenter
        self.geometry = geometry if geometry is not None else GeometricProperties()
        self.llm = llm
        self.binary_classifier = binary_classifier

    def predict(self, image, generate_text=False, max_tokens=256):
        if not isinstance(image, Image.Image):
            with Image.open(image) as loaded:
                image = loaded.copy()

        classification = self.classifier.predict_with_scores(image)
        result = {
            "classification": classification,
            "binary_classification": None,
            "segmentation": None,
            "geometric_properties": None,
            "interpretation": None,
        }

        # Optional independent binary classifier; do not silently gate DINO on its output.
        if self.binary_classifier is not None:
            result["binary_classification"] = self.binary_classifier.predict_with_scores(image)

        # Segment tumor-positive examples, as in the repository README.
        if classification["label"] != "no_tumor" and self.segmenter is not None:
            mask = self.segmenter.predict(image)
            result["segmentation"] = mask
            result["geometric_properties"] = self.geometry.predict(image, mask)

        # Optional LLM text only; no MRI or identifiers sent to the provider.
        if generate_text:
            if self.llm is None:
                raise RuntimeError("Supply an LLM before requesting text.")
            prompt = (
    "Summarize these experimental MRI model outputs. "
    "Warn the user that these outputs are not a diagnosis "
    "and should not be considered reliable clinical findings. "
    "Suggest alternative and reliable sources of information. "
    "Interpret the classification results and segmentation mask properties. "
    f"Classification: {classification['label']}. "
    f"Geometry: {result['geometric_properties']}. "
    f"Do not exceed {max_tokens} tokens in your response. "
    "Ensure that all sentences are grammatically complete."
)
            result["interpretation"] = self.llm.generate(prompt,max_tokens=max_tokens)
        return result
