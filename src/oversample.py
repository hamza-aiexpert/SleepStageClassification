"""Leakage-free SMOTE in the CNN's embedding space.

The thesis applied Borderline-SMOTE to raw epochs before splitting, so synthetic
training samples were interpolated from test epochs. Here, per outer fold:

1. the CNN is trained as usual on inner-training subjects;
2. embeddings are extracted for inner-training and held-out epochs;
3. a scaler is fit on the real inner-training embeddings only;
4. SMOTE / Borderline-SMOTE oversamples the inner-training embeddings only;
5. a linear (multinomial logistic regression) head is fit on them;
6. held-out embeddings are only transformed and predicted.

The same head without step 4 is the control, so any change can be attributed
to SMOTE rather than to retraining the head.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    features, labels = [], []
    for inputs, targets in loader:
        features.append(model.embed(inputs.to(device)).cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(features), np.concatenate(labels)


def fit_feature_head(
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed: int,
    smote_kind: Optional[str] = None,
) -> Tuple[object, Dict[str, Dict[int, int]]]:
    """Fit scaler (+ optional SMOTE) + logistic-regression head on training data only.

    ``smote_kind`` is ``None`` (control), ``"borderline"`` or ``"regular"``.
    Returns the fitted pipeline and class counts before and after oversampling.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(train_x)
    features = scaler.transform(train_x)
    targets = train_y
    before = {int(k): int(v) for k, v in zip(*np.unique(train_y, return_counts=True))}

    if smote_kind is not None:
        from imblearn.over_sampling import SMOTE, BorderlineSMOTE

        smallest = min(before.values())
        k = max(1, min(5, smallest - 1))
        if smote_kind == "borderline":
            sampler = BorderlineSMOTE(random_state=seed, k_neighbors=k)
        elif smote_kind == "regular":
            sampler = SMOTE(random_state=seed, k_neighbors=k)
        else:
            raise ValueError(f"Unknown SMOTE kind: {smote_kind!r}")
        features, targets = sampler.fit_resample(features, targets)
    after = {int(k): int(v) for k, v in zip(*np.unique(targets, return_counts=True))}

    head = LogisticRegression(max_iter=2000, random_state=seed)
    head.fit(features, targets)

    class Pipeline:
        def predict(self, x: np.ndarray) -> np.ndarray:
            return head.predict(scaler.transform(x))

    return Pipeline(), {"before": before, "after": after}
