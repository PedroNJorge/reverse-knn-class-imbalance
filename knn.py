from collections import Counter
import numpy as np
from phase1.distances import euclidean
from phase1.base import BaseEstimator


class KNNBase(BaseEstimator):
    def __init__(self, k=5, distance_func=euclidean, weights="uniform"):
        """Base class for Nearest neighbors classifier and regressor.

        Parameters
        ----------
        k : int, default 5
            The number of neighbors to take into account. If 0, all the
            training examples are used.
        distance_func : function, default euclidean distance
            A distance function taking two arguments. Any function from
            scipy.spatial.distance will do.
        weights : str, default 'uniform'
            Weight function used in prediction. Possible values:
            - 'uniform' : uniform weights. All points in each neighborhood
              are weighted equally.
            - 'inverse_squared' : weight points by the inverse of the square
              of their distance.
        """

        self.k = None if k == 0 else k
        self.distance_func = distance_func
        self.weights = weights

    def aggregate(self, neighbors_targets):
        raise NotImplementedError()

    def _predict(self, X=None):
        predictions = [self._predict_x(x) for x in X]
        return np.array(predictions)

    def _predict_x(self, x):
        """Predict the label of a single instance x."""

        # compute distances between x and all examples in the training set.
        distances = (self.distance_func(x, example) for example in self.X)

        # Sort all examples by their distance to x and keep their target value.
        neighbors = sorted(
            ((dist, target) for (dist, target) in zip(distances, self.y)),
            key=lambda x: x[0],
        )

        # Get targets of the k-nn and aggregate them (most common one or average).
        k_neighbors = neighbors[: self.k]
        neighbors_targets = [target for (_, target) in k_neighbors]
        neighbors_distances = [dist for (dist, _) in k_neighbors]
        return self.aggregate(neighbors_targets, distances=neighbors_distances)


class KNNClassifier(KNNBase):
    """Nearest neighbors classifier.

    Note: if there is a tie for the most common label among the neighbors, then
    the predicted label is arbitrary."""

    def aggregate(self, neighbors_targets, distances=None):
        """Return the most common target label."""
        if self.weights == "uniform":
            counter = Counter(neighbors_targets)
            max_freq = max(counter.values())

            # Get all labels with that frequency and return the smallest
            return min(label for label, freq in counter.items() if freq == max_freq)
        elif self.weights == "inverse_squared":
            # If any distance is 0, that point gets all the weight
            if any(d == 0 for d in distances):
                # Find the label of the point with 0 distance
                for d, t in zip(distances, neighbors_targets):
                    if d == 0:
                        return t

            weights = [1.0 / (d**2) for d in distances]

            # Sum weights for each class
            class_weights = {}
            for weight, target in zip(weights, neighbors_targets):
                class_weights[target] = class_weights.get(target, 0) + weight

            # Return the class with the maximum weight
            max_weight = max(class_weights.values())
            return min(label for label, weight in class_weights.items() if weight == max_weight)

        else:
            raise ValueError(f"Unknown weight type: {self.weights}")
