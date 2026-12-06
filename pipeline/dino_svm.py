import os
import joblib
import numpy as np
import pandas as pd
from .dino import DINOFeatureExtractor

###############################
# SVM Head
###############################

# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Original code retrieved from: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
# Author: Rim Missaoui 1,2, Marco Del Coco 3 , Wajdi Saadaoui 4, Wided Hechkel 2,
# Abdelhamid Helali, Pierluigi Carcagni, and MarcoLeo

# Implementation based on: https://doi.org/10.3390/electronics15050952
# Adapted: Modifications performed using OpenAI ChatGPT
# ==========================================
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline


class DINOSVMClassifier:
    def __init__(self, svm_path=None, extractor=None):
        self.extractor = extractor if extractor is not None else DINOFeatureExtractor()
        # Load fitted DINO-SVM model (trusted checkpoint only).
        self.svm_model = joblib.load(svm_path) if svm_path is not None else self.build_svm_model()

    @staticmethod
    def build_svm_model():
        return Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=0.90, svd_solver='full')),
            ('svm', SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                class_weight='balanced'
            ))
        ])

    def DINO_feature_extraction(self, image):
        return self.extractor.DINO_feature_extraction(image)

    def predict(self, image):
        features = self.DINO_feature_extraction(image).reshape(1, -1)
        return self.svm_model.predict(features)[0]

    def predict_with_scores(self, image):
        features = self.DINO_feature_extraction(image).reshape(1, -1)
        predicted_label = self.svm_model.predict(features)[0]
        scores = self.svm_model.decision_function(features)[0]
        return {"label": str(predicted_label), "decision_scores": {str(c): float(s) for c, s in zip(self.svm_model.classes_, scores)}}

    def fit(self, X_train, y_train, checkpoint_dir=None, SEED=42):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        print("Running cross-validation...")
        results = cross_validate(
            self.svm_model, X_train, y_train, cv=cv,
            scoring=['accuracy', 'precision_macro', 'recall_macro', 'f1_macro'],
            return_train_score=True, n_jobs=-1
        )
        results_df = pd.DataFrame(results)
        print("Fitting final SVM model...")
        self.svm_model.fit(X_train, y_train)
        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            results_df.to_csv(os.path.join(checkpoint_dir, 'DINO_SVM_results.csv'), index=False)
            joblib.dump(self.svm_model, os.path.join(checkpoint_dir, 'dino_svm_final.pkl'))
        return results_df
