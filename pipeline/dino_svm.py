import os
import joblib
import numpy as np
import pandas as pd
from .dino import DINOFeatureExtractor
from .uncertainty import probability_summary

###############################
# SVM Head
###############################
# Original code retrieved from: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
# Implementation based on: https://doi.org/10.3390/electronics15050952
# Adapted with ChatGPT; probability margin adapted from P3/uncertainty_vs_iou.ipynb.
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline


class DINOSVMClassifier:
    def __init__(self, svm_path=None, extractor=None):
        self.extractor = extractor if extractor is not None else DINOFeatureExtractor()
        self.svm_model = joblib.load(svm_path) if svm_path is not None else self.build_svm_model()

    @staticmethod
    def build_svm_model():
        return Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=0.90, svd_solver='full')),
            ('svm', SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced'))
        ])

    def DINO_feature_extraction(self, image):
        return self.extractor.DINO_feature_extraction(image)

    def predict(self, image):
        return self.predict_with_scores(image)['label']

    def predict_with_scores(self, image):
        features = self.DINO_feature_extraction(image).reshape(1, -1)
        decision_label = str(self.svm_model.predict(features)[0])
        scores = np.asarray(self.svm_model.decision_function(features)[0])
        classes = self.svm_model.classes_
        if scores.ndim != 1 or len(scores) != len(classes):
            raise ValueError('Expected multiclass one-vs-rest decision scores.')
        uncertainty = probability_summary(self.svm_model, features)
        # P3 uses probability argmax; do not mix it with SVC.predict when they disagree.
        label = uncertainty['predicted'] if uncertainty is not None else decision_label
        return {'label': label, 'decision_label': decision_label,
                'decision_scores': {str(c): float(s) for c, s in zip(classes, scores)},
                'uncertainty': uncertainty}

    def fit(self, X_train, y_train, checkpoint_dir=None, SEED=42):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        print('Running cross-validation...')
        results = cross_validate(self.svm_model, X_train, y_train, cv=cv,
            scoring=['accuracy', 'precision_macro', 'recall_macro', 'f1_macro'],
            return_train_score=True, n_jobs=-1)
        results_df = pd.DataFrame(results)
        print('Fitting final SVM model...')
        self.svm_model.fit(X_train, y_train)
        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            results_df.to_csv(os.path.join(checkpoint_dir, 'DINO_SVM_results.csv'), index=False)
            joblib.dump(self.svm_model, os.path.join(checkpoint_dir, 'dino_svm_final.pkl'))
        return results_df
