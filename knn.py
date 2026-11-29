"""Exact Euclidean nearest-neighbor classification implemented with NumPy."""

import numpy as np


def pixel_features(images):
    """Average each 2x2 block, then flatten the 16x16 RGB image."""
    blocks = images.reshape(-1, 16, 2, 16, 2, 3)
    return blocks.mean(axis=(2, 4), dtype=np.float32).reshape(-1, 16 * 16 * 3)


class KNNClassifier:
    def __init__(self, class_count):
        self.class_count = class_count

    def fit(self, features, labels):
        """KNN stores training examples and their squared norms."""
        self.features = np.ascontiguousarray(features)
        self.labels = labels
        self.squared_norms = np.einsum("ij,ij->i", self.features, self.features)
        return self

    def predict_many(self, features, k_values, batch_size=128):
        """Compute neighbors once per batch and reuse them for all k values."""
        max_k = max(k_values)
        if min(k_values) < 1 or max_k > len(self.labels):
            raise ValueError("Each k must be between 1 and the training set size")

        predictions = {k: np.empty(len(features), dtype=np.intp) for k in k_values}
        for start in range(0, len(features), batch_size):
            batch = features[start:start + batch_size]
            # The query squared norm is constant across each row, so omit it.
            distances = batch @ self.features.T
            distances *= -2
            distances += self.squared_norms
            nearest = np.argpartition(distances, max_k - 1, axis=1)[:, :max_k]
            nearest_distances = np.take_along_axis(distances, nearest, axis=1)
            if max_k < len(self.labels):
                # Keep the training order when equal distances cross the cutoff.
                cutoff = nearest_distances.max(axis=1, keepdims=True)
                tied = np.count_nonzero(distances == cutoff, axis=1)
                retained = np.count_nonzero(nearest_distances == cutoff, axis=1)
                for row in np.flatnonzero(tied > retained):
                    nearest[row] = np.argsort(distances[row], kind="stable")[:max_k]
                    nearest_distances[row] = distances[row, nearest[row]]
            order = np.lexsort((nearest, nearest_distances), axis=1)
            neighbors = self.labels[np.take_along_axis(nearest, order, axis=1)]

            rows = np.arange(len(batch))
            votes = np.zeros((len(batch), self.class_count), dtype=np.int32)
            for rank in range(max_k):
                votes[rows, neighbors[:, rank]] += 1
                k = rank + 1
                if k in predictions:
                    # Tied votes go to the class of the closest tied neighbor.
                    neighbor_votes = votes[rows[:, None], neighbors[:, :k]]
                    winners = neighbor_votes.argmax(axis=1)
                    predictions[k][start:start + len(batch)] = neighbors[rows, winners]
        return predictions
