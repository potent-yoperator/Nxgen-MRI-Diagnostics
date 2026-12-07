"""Classification uncertainty from P3/uncertainty_vs_iou.ipynb.

The probability margin is not an IoU estimate or clinical confidence.
"""
import numpy as np

MARGIN_CUTOFF = 0.5  # 50 percentage points, not 20 as in one notebook comment


def probability_summary(svm_model, features, cutoff=MARGIN_CUTOFF):
    """Use the notebook's probability argmax and top-two margin, if available."""
    if not callable(getattr(svm_model, 'predict_proba', None)):
        return None
    probabilities = np.asarray(svm_model.predict_proba(features)[0], dtype=float)
    classes = np.asarray(svm_model.classes_)
    if (len(probabilities) < 2 or probabilities.shape != classes.shape
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or np.any(probabilities > 1)
            or not np.isclose(probabilities.sum(), 1)):
        raise ValueError('Invalid SVM class probabilities.')
    top, second = np.argsort(probabilities)[::-1][:2]
    margin = float(probabilities[top] - probabilities[second])
    return {'predicted': str(classes[top]), 'confidence': float(probabilities[top]),
            'second_choice': str(classes[second]), 'second_confidence': float(probabilities[second]),
            'margin': margin, 'unsure': bool(margin < cutoff), 'cutoff': float(cutoff),
            'probabilities': {str(c): float(p) for c, p in zip(classes, probabilities)}}


def train_probability_svm(features_path, output_path):
    """P3's original-only SVM training, using trusted P1 training features only."""
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    # P1 saves object-array labels: load only the project's trusted archive.
    with np.load(features_path, allow_pickle=True) as data:
        X, y = data['X_train'], data['y_train'].astype(str)
    if X.ndim != 2 or X.shape[1] != 384 or y.shape != (len(X),):
        raise ValueError('Expected aligned P1 DINO features (N x 384) and labels.')
    if set(y) != {'glioma', 'meningioma', 'pituitary', 'no_tumor'}:
        raise ValueError('Expected the four BRISC classes.')
    svm = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.90, svd_solver='full')),
        ('svm', SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced',
                    probability=True, random_state=42))])
    svm.fit(X, y)
    from pathlib import Path
    import tempfile
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid leaving a partially written checkpoint if saving fails.
    with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix='.tmp', delete=False) as f:
        temp_path = Path(f.name)
    try:
        joblib.dump(svm, temp_path)
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return svm


def mask_iou(predicted, truth):
    """Offline evaluation only; requires a real reference mask."""
    predicted, truth = np.asarray(predicted, dtype=bool), np.asarray(truth, dtype=bool)
    if predicted.shape != truth.shape:
        raise ValueError('Masks must have the same shape.')
    union = np.count_nonzero(predicted | truth)
    return np.count_nonzero(predicted & truth) / union if union else float('nan')
