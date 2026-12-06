import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from sklearn.model_selection import StratifiedKFold
from .dino_svm import DINOSVMClassifier

class DINOAugmentation:
    def __init__(self, classifier):
        self.extractor = classifier.extractor
        self.svm_model = classifier.svm_model

    def rotation_features(self, paths, degrees=10, SEED=42):
        rng = np.random.default_rng(SEED)
        rotated_features = []

        for path in tqdm(paths, desc="Extracting rotated MRI features"):
            with Image.open(path) as scan:
                angle = float(rng.uniform(-10, 10)) * (degrees / 10)
                rotated = scan.convert("RGB").rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
                rotated_features.append(self.extractor.DINO_feature_extraction(rotated))

        X_rotated = np.stack(rotated_features)
        return X_rotated

    def gamma_features(self, paths, SEED=42):
        # Gamma augmentation: one contrast-adjusted view per training scan
        gamma_rng = np.random.default_rng(SEED)
        gamma_features = []

        for i, path in enumerate(tqdm(paths, desc="Gamma features")):
            gamma = np.exp(gamma_rng.uniform(-0.15, 0.15))

            with Image.open(path) as scan:
                original = scan.convert("RGB")
                pixels = np.asarray(original, dtype=np.float32) / 255.0
                adjusted = Image.fromarray(
                    np.rint(255 * pixels**gamma).astype(np.uint8)
                )

            gamma_features.append(self.extractor.DINO_feature_extraction(adjusted))

        X_gamma = np.stack(gamma_features)
        return X_gamma

    def compare(self, X_train, y_train, X_gamma, X_rotated, X_rotated_20, checkpoint_dir=None, SEED=42):
        for X in (X_gamma, X_rotated, X_rotated_20):
            if X.shape != X_train.shape:
                raise ValueError("Augmented and original feature matrices must match.")
        # ==========================================
        # CITATION / SOURCE ATTRIBUTION
        # Implementation based on: https://doi.org/10.3390/electronics15050952
        # Author: Rim Missaoui 1,2, Marco Del Coco 3 , Wajdi Saadaoui 4, Wided Hechkel 2,
        # Abdelhamid Helali, Pierluigi Carcagni, and MarcoLeo
        #
        # Adapted: Modifications were with ChatGPT
        # ==========================================


        # 5 fold cross-validation to verify hyperparameter performance
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=SEED
        )

        print("Running cross-validation...")
        from sklearn.base import clone
        from sklearn.metrics import accuracy_score, f1_score

        conditions = {
            "baseline": None,
            "gamma": X_gamma,
            "rotation_10": X_rotated,
            "rotation_20": X_rotated_20,
        }

        rows = []
        for fold, (train, val) in enumerate(cv.split(X_train, y_train), start=1):
            for method, extra_features in conditions.items():
                X_fit = X_train[train]
                y_fit = y_train[train]

                if extra_features is not None:
                    X_fit = np.concatenate([X_fit, extra_features[train]])
                    y_fit = np.concatenate([y_fit, y_train[train]])

                fitted = clone(self.svm_model).fit(X_fit, y_fit)
                pred = fitted.predict(X_train[val])

                rows.append({
                    "fold": fold,
                    "method": method,
                    "accuracy": accuracy_score(y_train[val], pred),
                    "macro_f1": f1_score(y_train[val], pred, average="macro"),
                })

        comparison = pd.DataFrame(rows)
        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            comparison.to_csv(os.path.join(checkpoint_dir, "augmentation_folds_with20deg_and_gamma.csv"), index=False)
        return comparison
