from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, log_loss


def probabilities(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(z).all() or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Nonfinite logits or invalid temperature")
    z = z/temperature
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p/p.sum(axis=1, keepdims=True)


def classification_metrics(labels, p, bins=15):
    y, p = np.asarray(labels, dtype=int), np.asarray(p, dtype=float)
    if p.ndim != 2 or len(p) != len(y) or not len(y) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid probability matrix")
    k = p.shape[1]
    pred, confidence = p.argmax(1), p.max(1)
    correct = pred == y
    ece = 0.0
    for i in range(bins):
        mask = (confidence >= i/bins) & ((confidence < (i+1)/bins) if i < bins-1 else (confidence <= 1))
        if mask.any():
            ece += mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
    result = dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)), macro_f1=float(f1_score(y, pred, labels=list(range(k)), average="macro", zero_division=0)), nll=float(log_loss(y, p, labels=list(range(k)))), brier=float(np.mean(np.sum((p-np.eye(k)[y])**2, axis=1))), brier_definition="mean sum over K classes (binary equals 2*positive-class Brier)", ece=float(ece), ece_bins=bins, confusion_matrix=confusion_matrix(y, pred, labels=list(range(k))).tolist(), roc_auc=None, pr_auc=None)
    if len(np.unique(y)) == k:
        result["roc_auc"] = float(roc_auc_score(y, p[:,1]) if k == 2 else roc_auc_score(y,p,multi_class="ovr",average="macro"))
        result["pr_auc"] = float(average_precision_score(y,p[:,1]) if k == 2 else average_precision_score(np.eye(k)[y],p,average="macro"))
    # Include whole confidence-tie groups; do not order ties using sample IDs/labels.
    order = np.argsort(-confidence, kind="stable")
    endpoints = np.r_[np.flatnonzero(np.diff(confidence[order]) != 0)+1, len(y)]
    errors = np.cumsum(~correct[order])
    result["risk_coverage"] = [{"coverage":float(n/len(y)), "risk":float(errors[n-1]/n), "confidence_threshold":float(confidence[order[n-1]])} for n in endpoints]
    return result
