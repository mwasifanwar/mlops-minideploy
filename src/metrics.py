import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def classification_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }

def psi(expected: np.ndarray, actual: np.ndarray, bins=10):
    # population stability index (simple drift check for one feature)
    e_hist, edges = np.histogram(expected, bins=bins)
    a_hist, _ = np.histogram(actual, bins=edges)
    e = e_hist / max(e_hist.sum(), 1)
    a = a_hist / max(a_hist.sum(), 1)
    a = np.where(a==0, 1e-6, a)
    e = np.where(e==0, 1e-6, e)
    return float(((a - e) * np.log(a / e)).sum())
