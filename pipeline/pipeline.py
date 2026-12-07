from PIL import Image
import numpy as np
from .geometric_properties import GeometricProperties, load_tumor_mask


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
        uncertainty = classification.get('uncertainty')
        result = {'classification': classification, 'binary_classification': None,
                  'segmentation': None, 'geometric_properties': None, 'interpretation': None}

        if self.binary_classifier is not None:
            result['binary_classification'] = self.binary_classifier.predict_with_scores(image)

        # P3: also segment no_tumor predictions when flagged unsure. If probabilities
        # are unavailable retain the original gate, without claiming the model is sure.
        if self.segmenter is not None and (classification['label'] != 'no_tumor'
                or (uncertainty is not None and uncertainty['unsure'])):
            mask = self.segmenter.predict(image)
            # P3 removes <20-pixel components; keep measurements, mask and overlay consistent.
            mask = Image.fromarray(load_tumor_mask(mask).astype(np.uint8) * 255)
            result['segmentation'] = mask
            result['geometric_properties'] = self.geometry.predict(image, mask)

        if generate_text:
            if self.llm is None:
                raise RuntimeError('Supply an LLM before requesting text.')
            from .report_generator import build_facts, SYSTEM_PROMPT
            import json
            prompt = SYSTEM_PROMPT + '\nFacts: ' + json.dumps(build_facts(result), allow_nan=False)
            result['interpretation'] = self.llm.generate(prompt, max_tokens=max_tokens)
        return result
