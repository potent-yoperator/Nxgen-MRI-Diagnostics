import torch
import numpy as np
from PIL import Image
from tqdm.auto import tqdm
from transformers import ViTImageProcessor, ViTModel

# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Original code retrieved from: https://arxiv.org/abs/2104.14294
# Author: Mathilde Caron, Hugo Touvron, Ishan Misra, Herve Jegou, Julien Mairal,
#Piotr Bojanowski, Armand Joulin
# Adapted: Altered with Gemini to enhance Cuda performance
# ==========================================

########################################
# Build the DINO ViTransformer Model
#########################################



class DINOFeatureExtractor:
    def __init__(self, model_dir="facebook/dino-vits16", device=None, add_pooling_layer=True):
        self.processor = ViTImageProcessor.from_pretrained(model_dir)
        self.model = ViTModel.from_pretrained(model_dir, add_pooling_layer=add_pooling_layer)

        # freeze model param
        self.model.requires_grad_(False)
        self.model.eval()

        # assign faster ecosystem
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)

    # ==========================================
    # CITATION / SOURCE ATTRIBUTION
    # Implementation based on:  https://doi.org/10.3390/electronics15050952
    # Author: Rim Missaoui 1,2, Marco Del Coco 3 , Wajdi Saadaoui 4, Wided Hechkel 2,
    # Abdelhamid Helali, Pierluigi Carcagni, and MarcoLeo

    # Original code retrieved partly from: https://arxiv.org/abs/2104.14294
    # Author: Mathilde Caron, Hugo Touvron, Ishan Misra, Herve Jegou, Julien Mairal,
    #Piotr Bojanowski, Armand Joulin

    # Adapted: paper did not specify patch size; Chat GPT helped modify script
    # ==========================================

    ########################################
    # Aumotates DINO feature extraction
    #########################################


    def DINO_feature_extraction(self, image):

        # Convert image to RGB
        image = image.convert('RGB')

        # Preprocess image
        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # Extract features
        with torch.inference_mode():
            outputs = self.model(
                **inputs,
                output_hidden_states=True
            )

        # Penultimate layer CLS token
        features = outputs.hidden_states[-2][:, 0, :]

        return features.cpu().numpy().flatten()

    def extract_dataset(self, classification_df):
        features = []
        for path in tqdm(classification_df['filepaths'], desc="Extracting Features"):
            with Image.open(path) as image:
                features.append(self.DINO_feature_extraction(image))
        return np.stack(features), classification_df['labels'].values
