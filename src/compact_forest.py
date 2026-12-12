"""Inference for an exact, compact export of a fitted sklearn random forest."""

import numpy as np
from scipy import sparse


def export_forest(pipeline):
    forest = pipeline.steps[-1][1]
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        nodes = tree.__getstate__()["nodes"]
        trees.append((
            nodes["left_child"].astype(np.int32),
            nodes["right_child"].astype(np.int32),
            nodes["feature"].astype(np.int32),
            nodes["threshold"].copy(),
            tree.value[:, 0, 0].copy(),
            nodes["missing_go_to_left"].astype(bool),
        ))
    return pipeline[:-1], trees


def predict_forest(artifact, data):
    preprocessing, trees = artifact
    transformed = preprocessing.transform(data)
    if sparse.issparse(transformed):
        transformed = transformed.toarray()
    features = np.asarray(transformed, dtype=np.float32)
    predictions = np.zeros(len(features), dtype=np.float64)
    rows = np.arange(len(features))
    for left, right, feature, threshold, value, missing_left in trees:
        node = np.zeros(len(features), dtype=np.int32)
        active = rows
        while active.size:
            current = node[active]
            split = left[current] != -1
            active = active[split]
            current = current[split]
            observed = features[active, feature[current]]
            goes_left = np.where(
                np.isnan(observed), missing_left[current], observed <= threshold[current]
            )
            node[active] = np.where(goes_left, left[current], right[current])
        predictions += value[node]
    return predictions / len(trees)
